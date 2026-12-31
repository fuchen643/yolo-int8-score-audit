"""Exact, data-free illustration of signed INT8 score requantization."""

from fractions import Fraction


def predict(score_step, output_step):
    """The score zero point is -128 and the shared grid has positive headroom."""
    if score_step <= 0 or output_step <= 0:
        raise ValueError('Both steps must be positive.')
    ratio = 2 * 255 * Fraction(score_step) / Fraction(output_step)
    if ratio < 1:
        return 'erased'
    if 1 < ratio < 3:
        return 'one positive level'
    return 'outside strict intervals'


def enumerate_levels(score_step, output_step, output_zero=-100):
    """Return the positive output offsets reachable by all 256 input codes."""
    if score_step <= 0 or output_step <= 0 or not -128 <= output_zero < 127:
        raise ValueError('Expected positive steps and a signed zero point below 127.')
    scale = Fraction(score_step) / Fraction(output_step)
    offsets = (round((q + 128) * scale) for q in range(-128, 128))
    return sorted({min(offset, 127 - output_zero) for offset in offsets if offset > 0})


def demo(check_ort=False):
    # Exact powers of two avoid binary approximation at the synthetic inputs.
    s = Fraction(1, 256)
    for step, expected in [(4, []), (1, [1]), (Fraction(1, 4), [1, 2, 3, 4])]:
        region = predict(s, step)
        levels = enumerate_levels(s, step)
        if levels != expected or (region == 'erased') != (not levels) or (
            region == 'one positive level'
        ) != (len(levels) == 1):
            raise AssertionError((step, region, levels))
        print(f'S={step}: {region}; positive offsets = {levels}')
        if check_ort:
            import sys
            from pathlib import Path

            sys.path.insert(0, str(Path(__file__).resolve().parent / 'replay'))
            from neuro_grid import kernel

            codes = kernel(float(s), -128, float(step), -100, True)
            reference = [min(127, -100 + round(i * s / step)) for i in range(256)]
            if codes.tolist() != reference:
                raise AssertionError(f'CPU output differed at S={step}')
    if check_ort:
        print('ONNX Runtime CPU: all 768 synthetic code mappings agree.')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ort', action='store_true', help='also run QLinearConcat on CPU')
    demo(parser.parse_args().ort)
