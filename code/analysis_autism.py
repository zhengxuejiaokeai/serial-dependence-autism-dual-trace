# -*- coding: utf-8 -*-
"""
Autism-specific analysis for the dual-trace serial-dependence model.

Maps two well-documented autism circuit themes onto the model's two slow traces:

  * hypo-prior / reduced prediction-updating  ->  reduced F (slow excitatory trace)
      prediction: reduced ATTRACTION, repulsion relatively spared.

  * E-I imbalance / PV hypofunction            ->  reduced PV (slow inhibitory trace)
      prediction: repulsion collapses, attraction enhanced (runaway pull toward
      the previous stimulus) because PV's gain control is lost.

The two themes therefore predict OPPOSITE changes to the attraction component,
which reconciles the contradictory serial-dependence findings in autism
(reduced vs. increased prior influence).

Run:  python analysis_autism.py
"""
import os
import csv
import numpy as np
from model import bias, P

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(OUT, exist_ok=True)

D = np.linspace(-1.6, 1.6, 33)


def curve(af, apv, sig_f=0.25, sig_pv=0.45, K=40):
    return [bias(d, af, sig_f, apv, sig_pv, K=K) for d in D]


def report():
    cases = [
        ('Intact',                2.0, 1.5),
        ('Hypo-prior (F down)',   1.0, 1.5),
        ('E-I imbalance (PV down)', 2.0, 1.0),
        ('E-I severe (PV down+)', 2.0, 0.5),
    ]
    print('=' * 78)
    print('Autism lesion signatures (bias, rad; positive = attraction toward theta1)')
    print('=' * 78)
    print(f'{"case":26s} {"att @ d=0.3":>13s} {"rep @ d=0.9":>13s}')
    rows = []
    for name, af, apv in cases:
        a = bias(0.3, af, 0.25, apv, 0.45, K=40)
        r = bias(0.9, af, 0.25, apv, 0.45, K=40)
        print(f'{name:26s} {a:+12.4f} {r:+12.4f}')
        rows.append((name, af, apv, a, r))
    return rows


def main():
    rows = report()

    # Full curves for the figures / inspection
    curves = {}
    for name, af, apv in [('intact', 2.0, 1.5),
                          ('hypo_prior', 1.0, 1.5),
                          ('ei_mild', 2.0, 1.0),
                          ('ei_severe', 2.0, 0.5)]:
        curves[name] = curve(af, apv)

    with open(os.path.join(OUT, 'autism_lesions.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'A_F', 'A_PV', 'attraction_d0.3', 'repulsion_d0.9'])
        for row in rows:
            w.writerow(row)
    print(f'\nSaved autism_lesions.csv to {OUT}')
    print('Attraction (hypo-prior) collapse:',
          round(rows[1][3] / rows[0][3], 3), 'of intact')
    print('Repulsion (E-I) collapse:',
          round(rows[2][4], 3), 'rad (intact', round(rows[0][4], 3), 'rad)')


if __name__ == '__main__':
    main()
