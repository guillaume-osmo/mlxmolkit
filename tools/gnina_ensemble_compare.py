"""Compare the calibrated ensemble with GNINA fast and both calibrated members.

Pass the original panel, previous DecoyDB fit, joint CrossDocked and DecoyDB
fit, raw ensemble, calibrated ensemble and calibrated fast control. Unprefixed
changes compare the calibrated ensemble with unmodified fast. The vs_previous_
and vs_joint_ fields use the corresponding member as reference. The vs_raw_
and vs_fast_calibrated_ fields report paired changes in pose log loss.
"""

from tools.gnina_mix_compare import compare_members, comparison_cli


def matched_rows(original, previous, joint, raw, calibrated, *, control, pilot=None):
    return compare_members(
        original,
        {"previous": previous, "joint": joint},
        raw,
        calibrated,
        control=control,
        pilot=pilot,
    )


def main():
    comparison_cli(__doc__, ("previous", "joint"), matched_rows)


if __name__ == "__main__":
    main()
