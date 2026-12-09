"""Regenerate every table and figure of analysis.base from the results archive, in dependency order."""
from analysis.base import labels, monitoring, populations, retention, rounds, targeting


def main():
    rounds.main()          # labels reads rounds.csv
    populations.main()
    labels.main()          # targeting reads the a2 tables
    targeting.main()
    retention.main()
    monitoring.main()


if __name__ == '__main__':
    main()
