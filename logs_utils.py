"""
Logging utilities for the federated learning intrusion detection system.

This module provides consistent logging and printing utilities that separate
terminal display (with colours and timestamps) from log file entries (clean text).
"""

import re
import sys
import logging
from datetime import datetime
from typing import Optional, Dict
from includes.colours import Colours


def ray_aware_print(message: str, logger: Optional[logging.Logger] = None) -> None:
    """
    Print function that works better with Ray actors and provides clean logging.
    
    This function prints colored messages to the terminal while logging clean
    versions (without ANSI escape sequences) to log files.
    
    Args:
        message: The message to print and optionally log
        logger: Optional logger instance to write clean message to
        
    Example:
        >>> logger = logging.getLogger('test')
        >>> ray_aware_print(f'{Colours.RED.value}Error occurred{Colours.NORMAL.value}', logger)
        # Terminal shows: Error occurred (in red)
        # Log file gets: Error occurred (no colour codes)
    """
    print(message)
    sys.stdout.flush()
    
    if logger:
        # Strip all ANSI escape sequences for clean logging
        clean_message = re.sub(r'\033\[[0-9;]*m', '', message)
        logger.info(clean_message)


def log_and_print(base_message: str, 
                  logger: logging.Logger, 
                  client_id: Optional[str] = None, 
                  server_round: Optional[int] = None, 
                  colors: Optional[Dict[str, str]] = None) -> None:
    """
    Log a clean message and print a colored version with timestamp.
    
    This function provides clean separation between log messages (no colours, no manual timestamps)
    and terminal messages (colours, manual timestamps). The logger adds its own timestamp to 
    log entries, while terminal output gets a manually formatted timestamp for immediate feedback.
    
    Args:
        base_message: The core message without colours or timestamps
        logger: Logger instance to write the clean message to
        client_id: Optional client ID for message formatting
        server_round: Optional server round number for message formatting
        colours: Optional dictionary with colour formatting strings:
            - 'main': Main message colour
            - 'round_label': Colour for "Round" text
            - 'round_num': Colour for round number
            - 'client_num': Colour for client ID
            - 'reset': Colour reset sequence
            
    Example:
        >>> logger = logging.getLogger('client-1')
        >>> log_and_print('training model', logger, '1', 2, {
        ...     'main': Colours.YELLOW.value,
        ...     'round_label': Colours.YELLOW.value,
        ...     'round_num': Colours.BLUE.value,
        ...     'client_num': Colours.BLUE.value,
        ...     'reset': Colours.NORMAL.value
        ... })
        # Terminal: "YYYY-MM-DD hh:mm:ss Round 2: Client 1 training model" (colored)
        # Log file: "YYYY-MM-DD hh:mm:ss,mmm - client-1 - INFO - Round 2: Client 1 training model"
    """
    # Create clean log message
    if server_round is not None and client_id is not None:
        log_msg = f'Round {server_round}: Client {client_id} {base_message}'
    elif server_round is not None:
        log_msg = f'Round {server_round}: {base_message}'
    elif client_id is not None:
        log_msg = f'Client {client_id} {base_message}'
    else:
        log_msg = base_message
    
    # Log without timestamp (logger adds its own)
    logger.info(log_msg)
    
    # Create colored terminal message with timestamp
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if colors and server_round is not None and client_id is not None:
        terminal_msg = (f'{now} {colors.get("main", "")}{colors.get("round_label", "")}'
                       f'Round {colors.get("round_num", "")}{server_round}{colors.get("main", "")}: '
                       f'Client {colors.get("client_num", "")}{client_id}{colors.get("main", "")} '
                       f'{base_message}{colors.get("reset", "")}')
    elif colors and server_round is not None:
        terminal_msg = (f'{now} {colors.get("main", "")}{colors.get("round_label", "")}'
                       f'Round {colors.get("round_num", "")}{server_round}{colors.get("main", "")}: '
                       f'{base_message}{colors.get("reset", "")}')
    elif server_round is not None and client_id is not None:
        terminal_msg = f'{now} Round {server_round}: Client {client_id} {base_message}'
    elif server_round is not None:
        terminal_msg = f'{now} Round {server_round}: {base_message}'
    elif client_id is not None:
        terminal_msg = f'{now} Client {client_id} {base_message}'
    else:
        terminal_msg = f'{now} {base_message}'
    
    # Print to terminal only (don't log again)
    print(terminal_msg)
    sys.stdout.flush()


def simple_colored_print(message: str, color: str = '', timestamp: bool = True) -> None:
    """
    Simple utility for printing colored messages with optional timestamps.
    
    This is useful for simple status messages, errors, or informational output
    that doesn't need to be logged to files.
    
    Args:
        message: The message to print
        colour: Colour code to use (from Colours enum)
        timestamp: Whether to add a timestamp prefix
        
    Example:
        >>> simple_colored_print('Simulation started', Colours.GREEN.value)
        # Output: "YYYY-MM-DD hh:mm:ss Simulation started" (in green)
        
        >>> simple_colored_print('Error occurred', Colours.RED.value, timestamp=False)
        # Output: "Error occurred" (in red, no timestamp)
    """
    if timestamp:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_message = f'{now} {color}{message}{Colours.NORMAL.value if color else ""}'
    else:
        formatted_message = f'{color}{message}{Colours.NORMAL.value if color else ""}'
    
    print(formatted_message)
    sys.stdout.flush()


def server_log_and_print(message: str, 
                        logger: logging.Logger, 
                        server_round: Optional[int] = None,
                        component: str = "Server",
                        color: str = Colours.YELLOW.value) -> None:
    """
    Specialized logging function for server components.
    
    This provides consistent formatting for server-side messages across different
    server components (main server, enhanced server, anomaly detection, etc.).
    
    Args:
        message: The core message to log and print
        logger: Logger instance for clean logging
        server_round: Optional round number
        component: Component name (e.g., "Server", "Enhanced Server", "Anomaly Detector")
        colour: Colour for terminal output
        
    Example:
        >>> logger = logging.getLogger('server')
        >>> server_log_and_print('Starting evaluation', logger, 1, "Enhanced Server", Colours.CYAN.value)
        # Terminal: "YYYY-MM-DD hh:mm:ss Round 1: Enhanced Server - Starting evaluation" (colored)
        # Log: "YYYY-MM-DD hh:mm:ss,mmm - server - INFO - Round 1: Enhanced Server - Starting evaluation"
    """
    if server_round is not None:
        log_msg = f'Round {server_round}: {component} - {message}'
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        terminal_msg = f'{now} {color}Round {Colours.BLUE.value}{server_round}{color}: {component} - {message}{Colours.NORMAL.value}'
    else:
        log_msg = f'{component} - {message}'
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        terminal_msg = f'{now} {color}{component} - {message}{Colours.NORMAL.value}'
    
    logger.info(log_msg)
    print(terminal_msg)
    sys.stdout.flush()


def print_and_log(message: str, logger: logging.Logger, color: str = "") -> None:
    """
    Simple utility to print colored message with timestamp and log clean message.
    
    This is useful for outputting raw lines (like box borders) that need to appear
    in both console and logs without any additional formatting or prefixes.
    
    Args:
        message: The message to print and log (no modifications)
        logger: Logger instance for clean logging
        colour: Optional colour code for terminal output
        
    Example:
        >>> logger = logging.getLogger('server')
        >>> print_and_log('┌─ LAYER 1 ──┐', logger, Colours.GREEN.value)
        # Terminal: "YYYY-MM-DD hh:mm:ss ┌─ LAYER 1 ──┐" (in green)
        # Log: "┌─ LAYER 1 ──┐" (clean text)
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{now} {color}{message}{Colours.NORMAL.value if color else ''}")
    sys.stdout.flush()
    logger.info(message)


# Convenience colour dictionaries for common use cases
CLIENT_COLORS = {
    'main': Colours.YELLOW.value,
    'round_label': Colours.YELLOW.value,
    'round_num': Colours.BLUE.value,
    'client_num': Colours.BLUE.value,
    'reset': Colours.NORMAL.value
}

SERVER_COLORS = {
    'main': Colours.CYAN.value,
    'round_label': Colours.CYAN.value,
    'round_num': Colours.BLUE.value,
    'client_num': Colours.BLUE.value,
    'reset': Colours.NORMAL.value
}

SUCCESS_COLORS = {
    'main': Colours.GREEN.value,
    'round_label': Colours.GREEN.value,
    'round_num': Colours.BLUE.value,
    'client_num': Colours.BLUE.value,
    'reset': Colours.NORMAL.value
}

ERROR_COLORS = {
    'main': Colours.RED.value,
    'round_label': Colours.RED.value,
    'round_num': Colours.BLUE.value,
    'client_num': Colours.BLUE.value,
    'reset': Colours.NORMAL.value
}

WARNING_COLORS = {
    'main': Colours.YELLOW.value,
    'round_label': Colours.YELLOW.value,
    'round_num': Colours.BLUE.value,
    'client_num': Colours.BLUE.value,
    'reset': Colours.NORMAL.value
}

CL_COLORS = {
    'main': Colours.MAGENTA.value,
    'round_label': Colours.MAGENTA.value,
    'round_num': Colours.BLUE.value,
    'client_num': Colours.BLUE.value,
    'reset': Colours.NORMAL.value
}


def cl_log_and_print(message: str, logger: logging.Logger, strategy: str = "CL") -> None:
    """
    Log and print messages for Continual Learning operations.
    
    This provides consistent formatting for CL-related messages with 
    magenta coloring to distinguish them from regular training logs.
    
    Args:
        message: The message to log and print
        logger: Logger instance for clean logging
        strategy: Strategy name (e.g., "EWC", "Rehearsal")
        
    Example:
        >>> logger = logging.getLogger('continual_learning')
        >>> cl_log_and_print('Adaptation Epoch 1: Loss=0.1234, Acc=0.9500', logger, "EWC")
        # Terminal: "YYYY-MM-DD hh:mm:ss [EWC] Adaptation Epoch 1: Loss=0.1234, Acc=0.9500" (in magenta)
        # Log: "[EWC] Adaptation Epoch 1: Loss=0.1234, Acc=0.9500"
    """
    log_msg = f'[{strategy}] {message}'
    logger.info(log_msg)
    
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    terminal_msg = f'{now} {Colours.MAGENTA.value}[{strategy}] {message}{Colours.NORMAL.value}'
    print(terminal_msg)
    sys.stdout.flush()