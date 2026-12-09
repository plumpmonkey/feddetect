"""Regenerate every table of analysis.flagging from the results archive."""
from analysis.flagging import arrival, control


def main():
    arrival.main()
    control.main()


if __name__ == '__main__':
    main()
