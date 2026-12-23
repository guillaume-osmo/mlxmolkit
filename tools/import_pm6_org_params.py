"""Extract the PM6-ORG parameters from an OpenMOPAC checkout.

Usage: python tools/import_pm6_org_params.py /path/to/mopac
Reads src/models/parameters_for_PM6_ORG_C.F90 and writes the one-centre table
and the alpb/xfac pair table at the source's own precision. The source is
Apache-2.0, copyright 2021 Virginia Polytechnic Institute and State University.

MOPAC's switch.F90 replaces every array by its ORG counterpart, so a value the
source does not give is zero in the method. It is written as an explicit zero,
which keeps the loader from borrowing PM6's value.
"""
import argparse
import csv
from pathlib import Path
import re

ELEMENTS = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 11: 'Na', 12: 'Mg', 15: 'P', 16: 'S',
            17: 'Cl', 19: 'K', 20: 'Ca', 26: 'Fe', 27: 'Co', 30: 'Zn', 34: 'Se', 35: 'Br',
            53: 'I'}
FIELDS = dict(U_ss='uss_org', U_pp='upp_org', U_dd='udd_org',
              zeta_s='zs_org', zeta_p='zp_org', zeta_d='zd_org',
              beta_s='betas_org', beta_p='betap_org', beta_d='betad_org',
              s_orb_exp_tail='zsn_org', p_orb_exp_tail='zpn_org', d_orb_exp_tail='zdn_org',
              g_ss='gss_org', g_sp='gsp_org', g_pp='gpp_org', g_p2='gp2_org', h_sp='hsp_org',
              alpha='alp_org', F0SD='f0sd_org', G2SD='g2sd_org', rho_core='poc__org',
              Gaussian1_K='gues_org1', Gaussian1_L='gues_org2', Gaussian1_M='gues_org3')
NUMBER = r'([-+]?\d+\.?\d*(?:[dDeE][-+]?\d+)?)'


def _float(text):
    return float(text.lower().replace('d', 'e'))


def extract(source):
    """The rows of the one-centre table and of the pair table."""
    values = {(name.lower(), int(z)): _float(value) for name, z, value in re.findall(
        r'data\s+(\w+)\(\s*(\d+)\s*(?:,\s*1\s*)?\)\s*/\s*' + NUMBER + r'\s*/', source, re.I)}
    atoms = [dict(N=z, sym=symbol, **{field: values.get((name, z), 0.)
                                      for field, name in FIELDS.items()})
             for z, symbol in ELEMENTS.items()]
    pairs = {}
    for name, a, b, value in re.findall(
            r'^\s*(alpb|xfac)\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*' + NUMBER, source, re.I | re.M):
        a, b = sorted((int(a), int(b)), reverse=True)
        pairs.setdefault((a, b), {})[name.lower()] = _float(value)
    pairs = [(a, b, v['alpb'], v['xfac']) for (a, b), v in sorted(pairs.items())]
    return atoms, pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    args = parser.parse_args()
    source = args.checkout / 'src/models/parameters_for_PM6_ORG_C.F90'
    atoms, pairs = extract(source.read_text())
    data = Path(__file__).resolve().parents[1] / 'mlxmolkit/nddo/data'
    with (data / 'parameters_PM6_ORG_MOPAC.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(atoms[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(atoms)
    with (data / 'PWCCT_PM6_ORG_MOPAC.csv').open('w', newline='') as handle:
        csv.writer(handle, lineterminator='\n').writerows(pairs)
