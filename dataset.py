import os
import sys
from pathlib import Path
from tqdm import tqdm

import logging
import numpy as np
import pandas as pd
import torch

from includes.colours import Colours
from includes.mapping import class_mapping_34, class_mapping_8, class_mapping_7, class_mapping_2, X_columns, y_column
from partition_data import partition_data

from omegaconf import DictConfig, OmegaConf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from typing import Optional, List, Tuple

# Setup logging
logger = logging.getLogger('class_split')

# Global variable to store selected features (set during dataset preparation)
_selected_features: Optional[List[str]] = None


def get_selected_features() -> List[str]:
    """Get the currently selected feature list."""
    global _selected_features
    if _selected_features is None:
        return X_columns
    return _selected_features


def set_selected_features(features: Optional[List[str]]) -> None:
    """Set the selected feature list. Pass None to reset to all features."""
    global _selected_features
    _selected_features = features
    if features is not None:
        logger.info(f"Selected features set: {len(features)} features")
    else:
        logger.info("Selected features reset to all 46 features")

def prepare_dataset(num_partitions: int, data_path: str, train_size_pct: int, validation_ratio: float, 
                    random_seed: int, batch_size: int, test_loader_batch_size: int, num_classes: int,
                    partition_mode: str, simulation_mode: str, 
                    adaptive_fedavg_cfg: DictConfig,
                    smote_config: Optional['SMOTEConfig'] = None,
                    feature_selection_config: Optional[DictConfig] = None,
                    pickle_suffix: str = '',
                    scaler_fit_classes: Optional[List[int]] = None,
                    lifecycle: Optional[dict] = None,
                    subtype_partition: Optional[dict] = None,
                    scaler_rows: str = 'historical_fitting') -> tuple:
    """
    Prepares the dataset for the federated learning simulation.
    
    Parameters:
    num_partitions (int): The number of edge clients.
    data_path (str): The path to the dataset file.
    train_size_pct (int): The proportion of the 80% of the dataset that will be used by the edge clients.
    validation_ratio (float): The proportion of the training data that will be used for validation.
    random_seed (int): The random seed for the random number generator. - Fixed for reproducibility.
    batch_size (int): The batch size for the data loaders.
    smote_config: Optional SMOTE configuration for preprocessing mode.
    feature_selection_config: Optional feature selection configuration.
    pickle_suffix: '' for the pickles with a separately scaled test set, '_trainscaled'
        for the pair built by prepare_data.py.
    scaler_fit_classes: if given, re-standardise every feature using the mean and spread
        of the training rows of these classes only (the historically known classes), so
        that classes arriving later have no influence on the feature scales. Requires
        the saved scaler of the suffixed pickles to invert the stored standardisation.
    scaler_rows: with `lifecycle` and `scaler_fit_classes` given, which rows of each
        client's training partition the final scaler is fitted on: 'historical_fitting',
        the lifecycle fitting rows of the initial classes (the method's scaler, and the
        reference's), or 'training_rows', every row of the partition after the validation
        split (the conventional supervised scaler). Either way the fit happens after
        partitioning, so the client validation rows and the test set never enter it.
    """
    train_df, test_df = get_dataset(data_path, train_size_pct, num_classes,
                                    pickle_suffix=pickle_suffix, scaler_fit_classes=scaler_fit_classes)

    # Apply feature selection if configured
    selected_feature_columns = X_columns  # Default to all features
    if feature_selection_config is not None and feature_selection_config.enabled:
        from feature_selection import get_selected_features as get_fs_features
        selected_feature_columns = get_fs_features(
            OmegaConf.create({'feature_selection': feature_selection_config})
        )
        set_selected_features(selected_feature_columns)
        logger.info(f"Feature selection enabled: using {len(selected_feature_columns)} features")
        
        # Filter DataFrames to selected features
        train_df = train_df[selected_feature_columns + [y_column]]
        test_df = test_df[selected_feature_columns + [y_column]]

    # Apply SMOTE preprocessing if configured (traditional approach for comparison)
    if smote_config is not None and smote_config.enabled and smote_config.mode == 'preprocess':
        from smote_utils import preprocess_dataset_with_smote
        
        logger.info("Applying SMOTE preprocessing to balance training data...")
        feature_cols = selected_feature_columns
        X = train_df[feature_cols].values
        y = train_df[y_column].values
        
        X_balanced, y_balanced = preprocess_dataset_with_smote(X, y, smote_config)
        
        # Reconstruct DataFrame with balanced data
        train_df = pd.DataFrame(X_balanced, columns=feature_cols)
        train_df[y_column] = y_balanced
        
        logger.info(f"Training data after SMOTE: {len(train_df)} samples")

    client_X_train, client_y_train, client_X_val, client_y_val, server_test_dataset, partition_metadata = partition_data(
        train_df, test_df, num_partitions, validation_ratio, random_seed,
        batch_size, test_loader_batch_size, partition_mode, simulation_mode,
        adaptive_fedavg_cfg, subtype_partition=subtype_partition
    )
    if lifecycle is not None and scaler_fit_classes is not None:
        # The scaler is fitted on each client's historical
        # fitting rows only, never on calibration, validation or stream rows. Roles are a
        # function of (seed, client, labels), so they are known after the first partition;
        # the standardisation is affine, so it is corrected in place and the partition
        # repeated, which the seeded, label-stratified partition reproduces exactly.
        from annotation import client_roles
        from lifecycle import stream_of
        global _historical_scaler
        mean_old, std_old = _historical_scaler
        # the same per-client stream the client will build, so the fitting rows the scaler
        # sees are the fitting rows the client uses (a site can hold a different set of
        # classes, or have one removed from its historical data)
        stream = stream_of(lifecycle)
        raws = []
        for cid in range(num_partitions):
            yc = np.asarray(client_y_train[cid]).astype(np.int64).reshape(-1)
            arrivals_c, mixture_c, initial_c = stream.for_client(cid, list(lifecycle['initial']))
            r = client_roles(yc, cid, int(lifecycle['seed']), initial_c, arrivals_c,
                             mixture_c, int(lifecycle['monitoring_rounds']), int(lifecycle['window_size']),
                             float(lifecycle['fraction']),
                             **stream.role_options(lifecycle.get('arriving_fraction')))
            if scaler_rows == 'training_rows':
                rows = np.arange(len(yc), dtype=np.int64)
            elif scaler_rows == 'historical_fitting':
                rows = np.asarray(r['fit_idx'], dtype=np.int64)
            else:
                raise ValueError(f"scaler_rows must be 'historical_fitting' or 'training_rows', got {scaler_rows!r}")
            Xc = np.asarray(client_X_train[cid])[rows].reshape(len(rows), -1).astype(np.float64)
            raws.append(Xc * std_old + mean_old)
        raw = np.concatenate(raws)
        mean_new = raw.mean(0)
        std_new = raw.std(0)
        std_new = np.where(std_new > 0, std_new, 1.0)
        for df in (train_df, test_df):
            cur = df[X_columns].to_numpy(np.float64)
            df[X_columns] = ((cur * std_old + mean_old - mean_new) / std_new).astype(np.float32)
        _historical_scaler = (mean_new, std_new)
        what = 'historical fitting rows' if scaler_rows == 'historical_fitting' else 'training partition rows'
        logger.info(f"Re-standardised on {len(raw):,} {what} across {num_partitions} clients "
                    f"(lifecycle roles); largest mean shift from the all-rows scaling {float(np.abs((mean_new - mean_old) / std_old).max()):.4f} sd")
        first_y = [np.asarray(v).astype(np.int64).reshape(-1) for v in client_y_train]
        client_X_train, client_y_train, client_X_val, client_y_val, server_test_dataset, partition_metadata = partition_data(
            train_df, test_df, num_partitions, validation_ratio, random_seed,
            batch_size, test_loader_batch_size, partition_mode, simulation_mode,
            adaptive_fedavg_cfg, subtype_partition=subtype_partition
        )
        for cid in range(num_partitions):
            if not np.array_equal(first_y[cid], np.asarray(client_y_train[cid]).astype(np.int64).reshape(-1)):
                raise RuntimeError(f"partition of client {cid} changed between scaling passes; roles would not match")

    return client_X_train, client_y_train, client_X_val, client_y_val, server_test_dataset, partition_metadata



def get_dataset(data_path: str, train_size_pct: int, num_classes: int,
                pickle_suffix: str = '', scaler_fit_classes: Optional[List[int]] = None) -> pd.DataFrame:
    """
    Gets the data set either from a pickle file or creates
    the dataset from the CSV files and saves to a pickle for later use.

    Parameters:
    data_path (str): The path to the dataset file.
    train_size_pct (int): The proportion of the 80% of the dataset that will be used by the edge clients.
    """



    # The CSV corpus is only needed to build the pickle cache. Once both pickles exist
    # in the working directory, data_path is never read, so a missing CSV directory is
    # not an error.
    cache_files = [Path(f'./training_data_{train_size_pct}_pct{pickle_suffix}.pkl'),
                   Path(f'./testing_data_{train_size_pct}_pct{pickle_suffix}.pkl')]
    if pickle_suffix and not cache_complete_check(cache_files):
        raise FileNotFoundError(
            f"Suffixed pickles {[str(f) for f in cache_files]} are not built from CSV on demand. "
            f"Build the {train_size_pct} per cent pickles with prepare_data.py first.")
    cache_complete = all(f.is_file() for f in cache_files)

    orig_data_path = data_path
    if not Path(data_path).exists():
        # Fall back to the dataset directory relative to the working directory
        data_path = 'data/CICIoT2023/'

        if not Path(data_path).exists():
            if not cache_complete:
                missing = [str(f) for f in cache_files if not f.is_file()]
                raise FileNotFoundError(
                    f"Data path {orig_data_path} does not exist, and the pickle cache is "
                    f"incomplete (missing: {', '.join(missing)}). Either make the CSV "
                    f"corpus available at data_path, or copy the cached pickles into the "
                    f"working directory ({Path.cwd()})."
                )
            # Cache is complete: data_path is unused from here on.
            logger.info(f'Data path {orig_data_path} not present; using cached pickles instead.')
            data_path = orig_data_path

    logger.info(f'Dataset path:')
    logger.info(f'{data_path}')
    logger.info(f'Pickle cache complete: {cache_complete} (cwd: {Path.cwd()})')

    # Prepare the training and test data from the main CSV dataset
    # The dataset is nearly 13GB. It is split into 80% training and 20% test, and
    # `train_size_pct` % of the training data is used as the edge client data.
    # These functions return the dataframes for the training and test data.
    train_df = prep_train_data(train_size_pct, data_path, pickle_suffix)
    test_df = prep_test_data(train_size_pct, data_path, pickle_suffix)

    # Keep the 34-class label beside the mapped one. It is the only within-class partition
    # the dataset offers, since CICIoT2023 carries no device or capture identifiers, and the
    # SUBTYPE partition splits a class by it. It is not a
    # feature: `get_feature_columns` takes its columns from the mapping module's list.
    for df in (train_df, test_df):
        df['subtype'] = df['label'].astype(np.int64)

    # Convert the labels depending on the number of classes. It is already at 34 classes
    # in the dataframe, so it is converted for group (8 class) or binary (2 class) classification.
    logger.info(f'Converting labels for number of classes...')
    if num_classes == 8:
        logger.info("Group 8 Class Classifier... - Adjusting labels in test and train dataframes")
        
        # Map y column to the dict_7_classes values
        test_df['label'] = test_df['label'].map(class_mapping_8)
        train_df['label'] = train_df['label'].map(class_mapping_8)

    elif num_classes == 2:
        logger.info("Binary Classifier... - Adjusting labels in test and train dataframes")

        # Map y column to the dict_2_classes values
        test_df['label'] = test_df['label'].map(class_mapping_2)
        train_df['label'] = train_df['label'].map(class_mapping_2)

    else:
        logger.info("34 Class Classifier... - No adjustment needed")

    if scaler_fit_classes is not None:
        train_df, test_df = restandardise_on_classes(train_df, test_df, train_size_pct, list(scaler_fit_classes))

    return train_df, test_df


def cache_complete_check(files) -> bool:
    return all(Path(f).is_file() for f in files)


_historical_scaler = None   # (mean, std) over X_columns, set by restandardise_on_classes


def get_historical_scaler():
    return _historical_scaler


def restandardise_on_classes(train_df: pd.DataFrame, test_df: pd.DataFrame, train_size_pct: int,
                             classes: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Undo the stored standardisation with the saved scaler, then standardise every
    feature on the training rows of `classes` only, and apply that to both frames.
    Standardisation is affine, so this is exact. Features constant in those rows keep
    a unit scale, as StandardScaler does.
    """
    global _historical_scaler
    import pickle
    scaler_path = Path(f'./scaler_{train_size_pct}_pct.pkl')
    if not scaler_path.is_file():
        raise FileNotFoundError(f"{scaler_path} is needed to invert the stored scaling; "
                                f"build the {train_size_pct} per cent pickles with prepare_data.py.")
    with open(scaler_path, 'rb') as fh:
        saved = pickle.load(fh)
    stored_mean = np.asarray(saved.mean_, dtype=np.float64)
    stored_scale = np.asarray(saved.scale_, dtype=np.float64)

    mask = train_df[y_column].isin(classes).to_numpy()
    raw_known = train_df.loc[mask, X_columns].to_numpy(np.float64) * stored_scale + stored_mean
    mean = raw_known.mean(0)
    std = raw_known.std(0)
    std = np.where(std > 0, std, 1.0)
    _historical_scaler = (mean, std)

    for df in (train_df, test_df):
        raw = df[X_columns].to_numpy(np.float64) * stored_scale + stored_mean
        df[X_columns] = ((raw - mean) / std).astype(np.float32)

    logger.info(f"Re-standardised {len(X_columns)} features on {int(mask.sum()):,} training rows of "
                f"classes {classes} (historical-only scaling); "
                f"{int((raw_known.std(0) == 0).sum())} features constant in those rows kept unit scale")
    return train_df, test_df


def prep_train_data(train_size_pct: int, data_path: str, pickle_suffix: str = '')-> pd.DataFrame:
    """
    Prepares the training data.

    Parameters:
    train_size_pct (int): The proportion of the 80% of the dataset that will be used by the edge clients.
    data_path (str): The path to the dataset file.

    Returns:
    None
    """
    print(f'{Colours.YELLOW.value}Preparing training data...{Colours.NORMAL.value}')

    training_data_pickle_file = f'./training_data_{train_size_pct}_pct{pickle_suffix}.pkl'

    # Check for a pkl file for the training set.
    if os.path.isfile(training_data_pickle_file):
        logger.info(f'{training_data_pickle_file}file exists, loading data...')

        train_df = pd.read_pickle(training_data_pickle_file)
        logger.info('Training data loaded from pickle file.')

    else:
        df_sets = [k for k in os.listdir(data_path) if k.endswith('.csv')]
        df_sets.sort()

        # Split the training and test into 80% and 20% respectively
        training_sets = df_sets[:int(len(df_sets) * 0.8)]
        test_sets = df_sets[int(len(df_sets) * 0.8):]

        # Print the number of files in each set
        logger.info('Training sets: {}'.format(len(training_sets)))
        logger.info('Test sets: {}'.format(len(test_sets)))
        
        # Concatenate the training sets into a single dataframe
        # (tqdm is a progress bar)
        dfs = []
        logger.info('Loading training data...')
        for train_set in tqdm(training_sets):
            df = pd.read_csv(os.path.join(data_path, train_set))
            dfs.append(df)

        train_df = pd.concat(dfs, ignore_index=True)

        # Complete training data set size
        logger.info(f'Complete training data size: {train_df.shape}')

        # Map y column name to the dict_34_classes values - The pickle file will have
        # already mapped the values
        train_df['label'] = train_df['label'].map(class_mapping_34)

        # The training data is the 80% of the CSV files in the dataset. The test data is the remaining 20%.
        # The Ray federated learning simulation cannot hold all of the 80% training data, so the training
        # data is subsampled with train_test_split and the held-out part of that split is discarded.
        #
        # Subsampling this way gives a randomised selection of data from all the training CSV files,
        # stratified by attack type.
    
        # Percentage of original training data to use.
        logger.info(f"Splitting the data into {train_size_pct}%")

        X_train, X_test, y_train, y_test = train_test_split(train_df[X_columns], train_df[y_column], test_size= (1 - (train_size_pct / 100)), random_state=42, stratify=train_df[y_column])

        logger.info("Recombining the data...")
        # Recombine X_train, and y_train into a dataframe
        train_df = pd.concat([X_train, y_train], axis=1)

        # Scale the data
        scaler = StandardScaler()
        train_df[X_columns] = scaler.fit_transform(train_df[X_columns])

        # Save the output to a pickle file
        logger.info("Writing training data to pickle file...")
        train_df.to_pickle(training_data_pickle_file)

    logger.info("Training data size: {}".format(train_df.shape))

    logger.info(f'Scaling the data...')


    return train_df


def prep_test_data(train_size_pct: int, data_path: str, pickle_suffix: str = '') -> pd.DataFrame:

    logger.info(f'Preparing testing data...')

    testing_data_pickle_file = f'./testing_data_{train_size_pct}_pct{pickle_suffix}.pkl'

    # Check for a pkl file for the test set.
    if os.path.isfile(testing_data_pickle_file):
        logger.info(f"{testing_data_pickle_file} exists, loading data...")

        test_df = pd.read_pickle(testing_data_pickle_file)
        logger.info("Test data loaded from pickle file.")

    else:
        df_sets = [k for k in os.listdir(data_path) if k.endswith('.csv')]
        df_sets.sort()

        test_sets = df_sets[int(len(df_sets)*0.95):]      

        # Print the number of files in each set
        logger.info(f'test sets: {len(test_sets)}')
        
        # Concatenate the test sets into a single dataframe
        # (tqdm is a progress bar)
        dfs = []
        logger.info('Loading test data...')
        for test_set in tqdm(test_sets):
            df = pd.read_csv(os.path.join(data_path, test_set))
            dfs.append(df)

        test_df = pd.concat(dfs, ignore_index=True)

        # Complete test data set size
        logger.info(f'Complete test data size: {test_df.shape}')

        # Map y column name to the dict_34_classes values - The pickle file will have
        # already mapped the values
        test_df['label'] = test_df['label'].map(class_mapping_34)

        # Scale the data
        scaler = StandardScaler()
        test_df[X_columns] = scaler.fit_transform(test_df[X_columns])

        # Save the output to a pickle file
        logger.info(f"Writing test data to pickle file {testing_data_pickle_file}...")
        test_df.to_pickle(testing_data_pickle_file)

    logger.info("Testing data size: {}".format(test_df.shape))

    logger.info(f'Scaling the data...')



    return test_df
