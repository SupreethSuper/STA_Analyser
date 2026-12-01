#!/usr/bin/env python3
"""Strip trailing commas from parameter and port lists, in place.

tiny-gpu is written for Icarus/cocotb, which tolerates a comma before the
closing ')' of a parameter or port list:

    module scheduler #(
        parameter THREADS_PER_BLOCK = 4,
    ) (

That is illegal SystemVerilog.  Verilator and slang both reject it outright, so
it has to go before any synthesis flow will read the design.

Only a comma separated from its ')' by a newline is removed.  A comma and ')'
on the same line can legitimately mean an omitted positional port connection,
`u_foo(a, b, );`, which must be left alone.

    python3 fix_sv.py <dir_or_file> [...]
"""
import io
import sys
from pathlib import Path

NL = chr(10)


def strip_trailing_commas(text):
    out = []
    i, n, removed = 0, len(text), 0
    while i < n:
        if text[i] == ',':
            j, newline = i + 1, False
            while j < n and text[j].isspace():
                newline = newline or text[j] == NL
                j += 1
            if newline and j < n and text[j] == ')':
                i += 1          # drop the comma, keep the whitespace
                removed += 1
                continue
        out.append(text[i])
        i += 1
    return ''.join(out), removed


def main(argv):
    targets = []
    for a in argv:
        p = Path(a)
        if p.is_dir():
            targets += sorted(p.glob('*.sv')) + sorted(p.glob('*.v'))
        else:
            targets.append(p)
    total = 0
    for f in targets:
        with io.open(str(f), encoding='utf-8') as fh:
            text = fh.read()
        fixed, k = strip_trailing_commas(text)
        if k:
            with io.open(str(f), 'w', encoding='utf-8', newline=NL) as fh:
                fh.write(fixed)
            print('  {}: {} trailing comma(s) removed'.format(f.name, k))
            total += k
    print('  {} trailing comma(s) removed in total'.format(total))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:] or ['.']))
