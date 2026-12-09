from omegaconf import DictConfig
from includes.colours import Colours
from includes.mapping import X_columns as ALL_X_COLUMNS, y_column

from typing import List, Dict, Tuple, Literal, Set, Optional
from sklearn.model_selection import StratifiedKFold, train_test_split
from dataclasses import dataclass, field


import logging
import pandas as pd
import numpy as np
import sys
import tensorflow as tf

# Setup logging
main_logger = logging.getLogger('main')
class_split_logger = logging.getLogger('class_split')


@dataclass
class PartitionMetadata:
    """
    Metadata about data partitioning for non-IID tracking.
    
    Tracks which classes each client has, enabling:
    - Realistic injection mode (only inject to clients with the class)
    - Masked aggregation (weight averaging per neuron based on contributors)
    - Visualisation of data heterogeneity
    """
    # Which classes each client has: {client_id: set of class labels}
    client_class_distribution: Dict[int, Set[int]] = field(default_factory=dict)
    
    # Sample counts per client per class: {client_id: {class_label: count}}
    client_class_counts: Dict[int, Dict[int, int]] = field(default_factory=dict)

    # Sample counts per client per class per 34-class subtype, where the frame carries the
    # subtype column: {client_id: {class_label: {subtype: count}}}. It is what says whether
    # a subtype partition held, and it is recorded for
    # every mode so that a stratified run can be shown to carry every variant.
    client_subtype_counts: Dict[int, Dict[int, Dict[int, int]]] = field(default_factory=dict)
    
    # The partition mode used
    partition_mode: str = "STRATIFIED"
    
    # Number of clients
    num_clients: int = 0
    
    def get_clients_with_class(self, class_label: int) -> List[int]:
        """Return list of client IDs that have data for a given class."""
        return [cid for cid, classes in self.client_class_distribution.items() 
                if class_label in classes]
    
    def get_heterogeneity_score(self) -> float:
        """
        Calculate Jensen-Shannon divergence across client distributions.
        Returns 0 for perfect IID, higher values for more heterogeneous.
        """
        if self.num_clients < 2:
            return 0.0
        
        # Get all classes across all clients
        all_classes = set()
        for classes in self.client_class_distribution.values():
            all_classes.update(classes)
        all_classes = sorted(all_classes)
        
        # Build distribution matrix
        distributions = []
        for cid in range(self.num_clients):
            counts = self.client_class_counts.get(cid, {})
            total = sum(counts.values()) if counts else 1
            dist = [counts.get(c, 0) / total for c in all_classes]
            distributions.append(dist)
        
        # Calculate mean distribution
        distributions = np.array(distributions)
        mean_dist = np.mean(distributions, axis=0)
        
        # Calculate JS divergence (symmetric KL)
        def kl_div(p, q):
            p = np.array(p) + 1e-10  # Avoid log(0)
            q = np.array(q) + 1e-10
            return np.sum(p * np.log(p / q))
        
        js_divs = []
        for dist in distributions:
            m = 0.5 * (np.array(dist) + mean_dist)
            js = 0.5 * kl_div(dist, m) + 0.5 * kl_div(mean_dist, m)
            js_divs.append(js)
        
        return float(np.mean(js_divs))
    
    def log_summary(self):
        """Log a summary of the partition distribution."""
        main_logger.info(f"Partition Mode: {self.partition_mode}")
        main_logger.info(f"Number of Clients: {self.num_clients}")
        main_logger.info(f"Heterogeneity Score (JS divergence): {self.get_heterogeneity_score():.4f}")
        
        for cid in range(self.num_clients):
            classes = sorted(self.client_class_distribution.get(cid, set()))
            counts = self.client_class_counts.get(cid, {})
            total = sum(counts.values())
            main_logger.info(f"  Client {cid}: {len(classes)} classes {classes}, {total} samples")


def get_feature_columns(train_df: pd.DataFrame) -> List[str]:
    """Get feature columns, respecting feature selection if applied."""
    try:
        from dataset import get_selected_features
        selected = get_selected_features()
        # Validate that selected features exist in the dataframe
        available = [col for col in selected if col in train_df.columns]
        if len(available) != len(selected):
            main_logger.warning(f"Some selected features not in dataframe. Using {len(available)} of {len(selected)}")
        return available
    except ImportError:
        return [col for col in ALL_X_COLUMNS if col in train_df.columns]


def partition_data(train_df: pd.DataFrame, test_df: pd.DataFrame, num_partitions:int, validation_ratio: float, 
                   random_seed: int, batch_size: int, test_loader_batch_size: int,
                   partition_mode: str, simulation_mode: str, 
                   adaptive_fedavg_cfg: DictConfig,
                   subtype_partition: Optional[Dict] = None) -> Tuple[List, List, List, List, tf.data.Dataset, PartitionMetadata]:
    """
    Partitions the dataset into multiple subsets for federated learning.

    Supports multiple partitioning modes:
    - STRATIFIED: Equal class distribution across clients (IID)
    - HALF_BENIGN: Alternating clients get mostly benign vs all classes (soft non-IID)
    - ONE_CLASS: Each client has benign + single attack class (hard non-IID)
    - LEAVE_ONE_OUT: Each client missing one specific class (hard non-IID)
    - SUBTYPE: stratified, except that the named classes are split by their 34-class
      subtype according to `subtype_partition`
    
    Returns:
        client_X_train, client_y_train, client_X_val, client_y_val: Per-client data
        test_tf_dataset: Server test dataset
        partition_metadata: PartitionMetadata with per-client class distribution
    """
    
    # Get feature columns (respects feature selection if applied)
    X_columns = get_feature_columns(train_df)
    
    # Lists to store data per client
    client_X_train = []
    client_y_train = []
    client_X_val = []
    client_y_val = []
    
    # Initialise partition metadata
    partition_metadata = PartitionMetadata(
        partition_mode=partition_mode,
        num_clients=num_partitions
    )

    main_logger.info(f'partition_mode: {partition_mode}, simulation_mode: {simulation_mode}')

    if subtype_partition and partition_mode != 'SUBTYPE':
        # an error, because the run would otherwise use the stratified partition
        # instead of the one the configuration asks for
        raise ValueError(
            f"subtype_partition is set but partition_mode is {partition_mode}: the subtype "
            f"split would be ignored and every client would receive every subtype. Set "
            f"partition_mode: SUBTYPE, or remove the block.")
    
    # All simulation modes use the same partitioning logic
    if partition_mode == 'STRATIFIED':
        client_X_train, client_y_train, client_X_val, client_y_val = _partition_stratified(
            train_df, X_columns, num_partitions, validation_ratio, random_seed
        )
        
    elif partition_mode == 'HALF_BENIGN':
        client_X_train, client_y_train, client_X_val, client_y_val = _partition_half_benign(
            train_df, X_columns, num_partitions, validation_ratio, random_seed
        )
        
    elif partition_mode == 'ONE_CLASS':
        client_X_train, client_y_train, client_X_val, client_y_val = _partition_one_class(
            train_df, X_columns, num_partitions, validation_ratio, random_seed
        )
        
    elif partition_mode == 'LEAVE_ONE_OUT':
        client_X_train, client_y_train, client_X_val, client_y_val = _partition_leave_one_out(
            train_df, X_columns, num_partitions, validation_ratio, random_seed
        )

    elif partition_mode == 'SUBTYPE':
        client_X_train, client_y_train, client_X_val, client_y_val = _partition_subtype(
            train_df, X_columns, num_partitions, validation_ratio, random_seed, subtype_partition
        )

    else:
        main_logger.error(f"Partition mode {partition_mode} is not supported. "
                         f"Choose from: STRATIFIED, HALF_BENIGN, ONE_CLASS, LEAVE_ONE_OUT, SUBTYPE")
        sys.exit(-1)
    
    # Build partition metadata from the actual data
    for i in range(len(client_y_train)):
        # Combine train and validation for full class picture
        all_labels = pd.concat([client_y_train[i], client_y_val[i]])
        unique_classes = set(all_labels.unique().tolist())
        partition_metadata.client_class_distribution[i] = unique_classes
        
        # Count samples per class
        counts = all_labels.value_counts().to_dict()
        partition_metadata.client_class_counts[i] = {int(k): int(v) for k, v in counts.items()}

        if 'subtype' in train_df.columns:
            sub = train_df['subtype'].reindex(all_labels.index)
            per_class: Dict[int, Dict[int, int]] = {}
            for cls, s_val in zip(all_labels.to_numpy(), sub.to_numpy()):
                if pd.isna(s_val):
                    continue
                d = per_class.setdefault(int(cls), {})
                d[int(s_val)] = d.get(int(s_val), 0) + 1
            partition_metadata.client_subtype_counts[i] = {c: dict(sorted(v.items()))
                                                           for c, v in sorted(per_class.items())}
        
    

    # print out the size of the partitions in train_loaders
    main_logger.info(f"Partition sizes:")

    for i in range (len(client_X_train)):
        class_split_logger.info(f'Client {i}')
        class_split_logger.info(f'client_X_train[{i}].shape: {client_X_train[i].shape}')
        class_split_logger.info(f'client_y_train[{i}].value_counts():{client_y_train[i].value_counts()}')
        class_split_logger.info(f'client_y_train[{i}].unique():{client_y_train[i].unique()}')
        class_split_logger.info(f'client_X_val[{i}].shape: {client_X_val[i].shape}')
        class_split_logger.info(f'client_y_val[{i}].value_counts():{client_y_val[i].value_counts()}')
        class_split_logger.info(f'client_y_val[{i}].unique():{client_y_val[i].unique()}')

        # Check that client_X_train[0] and client_X_train[1] contain different data
        class_split_logger.info(f"client_X_train[0].equals(client_X_train[1]): {client_X_train[0].equals(client_X_train[1])}")

    # Log partition metadata summary
    partition_metadata.log_summary()
    
    # Convert the testing dataframe to numpy arrays
    server_X_test = test_df[X_columns]
    server_y_test = test_df[y_column]

    main_logger.info(f"server_X_test.shape: {server_X_test.shape}")
    main_logger.info(f"server_y_test.shape: {server_y_test.shape}")
    main_logger.info(f"server_y_test.value_counts(): {server_y_test.value_counts()}")
    main_logger.info(f"server_y_test.unique(): {server_y_test.unique()}")                

    # sets are all currently dataframes, convert to tensorflow datasets
    test_tf_dataset = tf.data.Dataset.from_tensor_slices((server_X_test, server_y_test))

    test_tf_dataset = test_tf_dataset.batch(test_loader_batch_size)

    test_tf_dataset = test_tf_dataset.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

    return client_X_train, client_y_train, client_X_val, client_y_val, test_tf_dataset, partition_metadata


def _partition_stratified(train_df: pd.DataFrame, X_columns: List[str], 
                          num_partitions: int, validation_ratio: float, 
                          random_seed: int) -> Tuple[List, List, List, List]:
    """
    STRATIFIED partitioning: Equal class distribution across all clients (IID).
    
    Each client receives proportionally equal samples from each class.
    This is the standard IID assumption used in most FL research.
    """
    main_logger.info(f"STRATIFIED partitioning: {num_partitions} clients with equal class distribution")
    
    client_X_train, client_y_train = [], []
    client_X_val, client_y_val = [], []
    
    skf = StratifiedKFold(n_splits=num_partitions, random_state=random_seed, shuffle=True)
    for train_index, test_index in skf.split(train_df[X_columns], train_df[y_column]):
        X_split = train_df[X_columns].iloc[test_index]
        y_split = train_df[y_column].iloc[test_index]

        # Split each partition into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X_split, y_split, test_size=validation_ratio, random_state=random_seed
        )

        client_X_train.append(X_train)
        client_y_train.append(y_train)
        client_X_val.append(X_val)
        client_y_val.append(y_val)
    
    return client_X_train, client_y_train, client_X_val, client_y_val


def _partition_subtype(train_df: pd.DataFrame, X_columns: List[str],
                       num_partitions: int, validation_ratio: float, random_seed: int,
                       spec: Optional[Dict]) -> Tuple[List, List, List, List]:
    """
    SUBTYPE partitioning: stratified, except that the
    classes named in `spec` are split by the 34-class subtype the pickles carry, so a site
    receives a subset of a class's variants. CICIoT2023 has no device or capture
    identifier, so the subtype is the within-class partition available.

    `spec` is {class: {client: [subtypes]}}. A class named there is governed entirely by
    it: a client the class does not list receives none of that class, so listing one DoS
    subtype per client gives each site one DoS variant. Every class not named is split
    evenly across all clients as STRATIFIED does. A subtype no client lists is dropped,
    and the drop is logged, so that a misspelt subtype does not lose data silently.

    The restriction covers everything a client holds, so its stream, its historical rows
    and its held-out samples all carry only the subtypes it is assigned.
    """
    if 'subtype' not in train_df.columns:
        raise ValueError("SUBTYPE partitioning needs the 34-class `subtype` column, which "
                         "dataset.get_dataset adds before the labels are mapped; this frame "
                         "has none, so the partition would silently be stratified")
    if not spec:
        raise ValueError("partition_mode SUBTYPE needs a `subtype_partition` block: "
                         "{class: {client: [subtypes]}}")
    allowed = {int(c): {int(cid): set(int(s) for s in subs) for cid, subs in (d or {}).items()}
               for c, d in spec.items()}
    main_logger.info(f"SUBTYPE partitioning: {num_partitions} clients; classes split by subtype "
                     + ", ".join(f"{c}: {sorted(v)}" for c, v in sorted(allowed.items())))

    rng = np.random.default_rng(random_seed)
    labels = train_df[y_column].to_numpy()
    subtypes = train_df['subtype'].to_numpy()
    positions = np.arange(len(train_df))
    per_client: List[List[np.ndarray]] = [[] for _ in range(num_partitions)]

    for c in sorted(set(int(v) for v in np.unique(labels))):
        rows = positions[labels == c]
        if c not in allowed:
            for cid, part in enumerate(np.array_split(rng.permutation(rows), num_partitions)):
                per_client[cid].append(part)
            continue
        for s in sorted(set(int(v) for v in np.unique(subtypes[rows]))):
            takers = sorted(cid for cid in range(num_partitions) if s in allowed[c].get(cid, set()))
            pool = rows[subtypes[rows] == s]
            if not takers:
                main_logger.warning(f"subtype {s} of class {c}: no client receives it, "
                                    f"{len(pool)} rows dropped")
                continue
            for cid, part in zip(takers, np.array_split(rng.permutation(pool), len(takers))):
                per_client[cid].append(part)

    client_X_train, client_y_train, client_X_val, client_y_val = [], [], [], []
    for cid in range(num_partitions):
        idx = np.concatenate(per_client[cid]) if per_client[cid] else np.empty(0, dtype=np.int64)
        idx = rng.permutation(idx)
        X_split, y_split = train_df[X_columns].iloc[idx], train_df[y_column].iloc[idx]
        X_train, X_val, y_train, y_val = train_test_split(
            X_split, y_split, test_size=validation_ratio, random_state=random_seed
        )
        client_X_train.append(X_train)
        client_y_train.append(y_train)
        client_X_val.append(X_val)
        client_y_val.append(y_val)
    return client_X_train, client_y_train, client_X_val, client_y_val


def _partition_half_benign(train_df: pd.DataFrame, X_columns: List[str], 
                           num_partitions: int, validation_ratio: float, 
                           random_seed: int, benign_class: int = 0,
                           benign_ratio: float = 0.95) -> Tuple[List, List, List, List]:
    """
    HALF_BENIGN partitioning: Alternating clients get mostly benign vs all classes (soft non-IID).
    
    - Even-indexed clients (0, 2, 4...): Get mostly benign traffic (benign_ratio, default 95%)
    - Odd-indexed clients (1, 3, 5...): Get full stratified distribution (all classes)
    
    This simulates realistic deployments where some sensors see mostly normal traffic
    while others are exposed to diverse attack traffic.
    
    All clients still have ALL classes, just in different proportions (soft non-IID).
    """
    main_logger.info(f"HALF_BENIGN partitioning: {num_partitions} clients, "
                    f"even clients get {benign_ratio*100:.0f}% benign")
    
    client_X_train, client_y_train = [], []
    client_X_val, client_y_val = [], []
    
    # Split benign and non-benign data
    benign_df = train_df[train_df[y_column] == benign_class]
    attack_df = train_df[train_df[y_column] != benign_class]
    
    # Create base stratified splits for even distribution
    skf = StratifiedKFold(n_splits=num_partitions, random_state=random_seed, shuffle=True)
    
    for i, (train_index, test_index) in enumerate(skf.split(train_df[X_columns], train_df[y_column])):
        if i % 2 == 0:
            # Even clients: mostly benign
            # Get this client's share of benign data (larger portion)
            benign_share = len(benign_df) // (num_partitions // 2 + 1)
            start_idx = (i // 2) * benign_share
            end_idx = min(start_idx + benign_share, len(benign_df))
            
            client_benign = benign_df.iloc[start_idx:end_idx]
            
            # Add small amount of attack data to avoid zero classes
            attack_share = int(len(client_benign) * (1 - benign_ratio) / benign_ratio)
            attack_sample = attack_df.sample(n=min(attack_share, len(attack_df)), 
                                             random_state=random_seed + i)
            
            client_df = pd.concat([client_benign, attack_sample], ignore_index=True)
        else:
            # Odd clients: full stratified distribution
            client_df = train_df.iloc[test_index]
        
        # Shuffle the client data
        client_df = client_df.sample(frac=1, random_state=random_seed + i).reset_index(drop=True)
        
        X_split = client_df[X_columns]
        y_split = client_df[y_column]

        # Split each partition into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X_split, y_split, test_size=validation_ratio, random_state=random_seed
        )

        client_X_train.append(X_train)
        client_y_train.append(y_train)
        client_X_val.append(X_val)
        client_y_val.append(y_val)
    
    return client_X_train, client_y_train, client_X_val, client_y_val


def _partition_one_class(train_df: pd.DataFrame, X_columns: List[str], 
                         num_partitions: int, validation_ratio: float, 
                         random_seed: int, benign_class: int = 0) -> Tuple[List, List, List, List]:
    """
    ONE_CLASS partitioning: Each client has benign + single attack class (hard non-IID).
    
    - Client 0: Benign + Attack class 1
    - Client 1: Benign + Attack class 2
    - Client 2: Benign + Attack class 3
    - ...
    
    This simulates specialized sensors that only see specific attack types
    (e.g., a web server sees web attacks, IoT device sees Mirai).
    
    NOTE: Requires num_partitions <= number of attack classes.
    For 8-class dataset: max 7 clients (classes 1-7 are attacks).
    
    WARNING: Hard non-IID - each client missing most classes.
    """
    # Get unique attack classes (exclude benign)
    all_classes = sorted(train_df[y_column].unique())
    attack_classes = [c for c in all_classes if c != benign_class]
    
    if num_partitions > len(attack_classes):
        main_logger.warning(f"ONE_CLASS: num_partitions ({num_partitions}) > attack classes ({len(attack_classes)}). "
                           f"Reducing to {len(attack_classes)} clients.")
        num_partitions = len(attack_classes)
    
    main_logger.info(f"ONE_CLASS partitioning: {num_partitions} clients, "
                    f"each with benign + 1 attack class")
    
    client_X_train, client_y_train = [], []
    client_X_val, client_y_val = [], []
    
    # Get benign data
    benign_df = train_df[train_df[y_column] == benign_class]
    benign_per_client = len(benign_df) // num_partitions
    
    for i in range(num_partitions):
        attack_class = attack_classes[i]
        
        # Get this client's benign share
        benign_start = i * benign_per_client
        benign_end = benign_start + benign_per_client if i < num_partitions - 1 else len(benign_df)
        client_benign = benign_df.iloc[benign_start:benign_end]
        
        # Get all data for this attack class
        attack_data = train_df[train_df[y_column] == attack_class]
        
        # Combine benign and attack
        client_df = pd.concat([client_benign, attack_data], ignore_index=True)
        client_df = client_df.sample(frac=1, random_state=random_seed + i).reset_index(drop=True)
        
        X_split = client_df[X_columns]
        y_split = client_df[y_column]

        # Split each partition into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X_split, y_split, test_size=validation_ratio, random_state=random_seed
        )

        client_X_train.append(X_train)
        client_y_train.append(y_train)
        client_X_val.append(X_val)
        client_y_val.append(y_val)
        
        main_logger.info(f"  Client {i}: Benign + Class {attack_class} "
                        f"({len(client_benign)} + {len(attack_data)} = {len(client_df)} samples)")
    
    return client_X_train, client_y_train, client_X_val, client_y_val


def _partition_leave_one_out(train_df: pd.DataFrame, X_columns: List[str], 
                             num_partitions: int, validation_ratio: float, 
                             random_seed: int) -> Tuple[List, List, List, List]:
    """
    LEAVE_ONE_OUT partitioning: Each client missing one specific class (hard non-IID).
    
    - Client 0: All classes EXCEPT class 1
    - Client 1: All classes EXCEPT class 2
    - Client 2: All classes EXCEPT class 3
    - ...
    
    This simulates partial network visibility where each sensor has a blind spot
    to one specific attack type.
    
    NOTE: Requires num_partitions <= number of classes - 1.
    For 8-class dataset: max 7 clients (each missing one of 7 attack classes).
    
    WARNING: Hard non-IID - each client missing one class.
    """
    all_classes = sorted(train_df[y_column].unique())
    num_classes = len(all_classes)
    
    # At most num_classes - 1 clients (each missing a different class)
    # Benign (class 0) is never removed - only attack classes
    attack_classes = [c for c in all_classes if c != 0]
    
    if num_partitions > len(attack_classes):
        main_logger.warning(f"LEAVE_ONE_OUT: num_partitions ({num_partitions}) > attack classes ({len(attack_classes)}). "
                           f"Reducing to {len(attack_classes)} clients.")
        num_partitions = len(attack_classes)
    
    main_logger.info(f"LEAVE_ONE_OUT partitioning: {num_partitions} clients, "
                    f"each missing 1 attack class")
    
    client_X_train, client_y_train = [], []
    client_X_val, client_y_val = [], []
    
    for i in range(num_partitions):
        # Class to exclude for this client
        excluded_class = attack_classes[i]
        
        # Get all data EXCEPT the excluded class
        client_df = train_df[train_df[y_column] != excluded_class].copy()
        
        # Sample to get roughly equal partition sizes
        target_size = len(train_df) // num_partitions
        if len(client_df) > target_size:
            # Stratified sample to maintain proportions
            client_df = client_df.groupby(y_column, group_keys=False).apply(
                lambda x: x.sample(n=min(len(x), int(target_size * len(x) / len(client_df))),
                                   random_state=random_seed + i)
            )
        
        client_df = client_df.sample(frac=1, random_state=random_seed + i).reset_index(drop=True)
        
        X_split = client_df[X_columns]
        y_split = client_df[y_column]

        # Split each partition into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X_split, y_split, test_size=validation_ratio, random_state=random_seed
        )

        client_X_train.append(X_train)
        client_y_train.append(y_train)
        client_X_val.append(X_val)
        client_y_val.append(y_val)
        
        present_classes = sorted(y_split.unique().tolist())
        main_logger.info(f"  Client {i}: Missing class {excluded_class}, "
                        f"has {len(present_classes)} classes: {present_classes}")
    
    return client_X_train, client_y_train, client_X_val, client_y_val
