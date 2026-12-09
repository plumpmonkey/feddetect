"""Initial-class recall changes between each confirmation round c and c + 1 under FedDetect, against
changes between other consecutive rounds from round 8, for the three HTTP-flood and SlowLoris
classes and for the other fourteen initial classes. Reads derived/finer_labels/data/fine34.json
and the arrival runs' aggregate records; prints the summary and writes the same text to
derived/finer_labels/data/retention_at_expansions.txt.

    python -m analysis.finer_labels.retention_at_expansions
"""
import json
import statistics as st

from analysis.finer_labels import measures as A

THREE = ('DDoS-SlowLoris', 'DDoS-HTTP_Flood', 'DoS-HTTP_Flood')


def main():
    D = json.load(open(A.data_dir() / 'fine34.json'))
    three = [k for k in A.INITIAL if A.NAME[k] in THREE]
    at, between, other_at, other_between, n_exp = [], [], [], [], 0
    for s in (110, 111, 112):
        aggs = A.aggregates(A.run_dir('arrival', s))
        conf = {int(t['confirmed_round']) for t in D['arrivals'][str(s)]['arrival']['types'].values() if t['confirmed_round']}
        n_exp += len([t for t in D['arrivals'][str(s)]['arrival']['types'].values() if t['confirmed_round']])
        for r in range(8, 57):
            for k in A.INITIAL:
                d = abs(100 * (A.recall(aggs[r + 1], k) - A.recall(aggs[r], k)))
                if k in three:
                    (at if r in conf else between).append((d, s, r, A.NAME[k]))
                else:
                    (other_at if r in conf else other_between).append((d, s, r, A.NAME[k]))

    def q(v):
        x = sorted(d for d, *_ in v)
        return {'median': round(st.median(x), 2), 'p90': round(x[int(.9 * len(x))], 2), 'max': round(x[-1], 2),
                'n': len(x), 'argmax': max(v)[1:]}
    lines = [f'expansions (confirmed types over the three seeds): {n_exp}',
             f'the three HTTP/SlowLoris classes at expansion rounds: {q(at)}',
             f'the three, other consecutive rounds from 8: {q(between)}',
             f'the other fourteen at expansion rounds: {q(other_at)}',
             f'the other fourteen, other rounds: {q(other_between)}']
    print('\n'.join(lines))
    (A.data_dir() / 'retention_at_expansions.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
