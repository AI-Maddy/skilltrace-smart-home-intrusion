"""Firmware helpers for skilltrace_mcu.c.
python3 gen_mcu_data.py [DATA_DIR]        write skilltrace_data.h from the .bin files of export_c_data.py
                                          (default: ../../../kits/offline_kit/data)
python3 gen_mcu_data.py --decode LOG OUT  turn the STCHECK lines of a console log into a check file
                                          (160 rows x 38 floats) for export_c_data.py --check"""
import os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIMS = {'stnet': (48, 12, 1), 'stmlp': (48, 6, 0), 'home_12': (12, 6, 160), 'home_28': (28, 6, 160), 'home_40': (40, 6, 160)}


def header(data_dir):
    out = []
    for name, dims in DIMS.items():
        b = open(os.path.join(data_dir, name + '.bin'), 'rb').read()
        assert struct.unpack('<iii', b[:12]) == dims, name
        v = struct.unpack('<%df' % ((len(b) - 12) // 4), b[12:])
        rows = ',\n'.join(','.join(float(x).hex() + 'f' for x in v[k:k + 8]) for k in range(0, len(v), 8))
        out.append(f'/* {name} dimensions {dims} */\nstatic const float data_{name}[] = {{\n{rows}\n}};\n')
    open(os.path.join(HERE, 'skilltrace_data.h'), 'w').write(''.join(out))


def decode(log, out):
    rows = {}
    for line in open(log, errors='replace'):
        a = line.split()
        if 'STCHECK' not in a:
            continue
        a = a[a.index('STCHECK') + 1:]
        t, part = int(a[0]), 0
        if a[1].startswith('part'):
            part, a = int(a[1][4:]), a[1:]
        rows.setdefault(t, {})[part] = [struct.unpack('<f', struct.pack('<I', int(h, 16)))[0] for h in a[1:]]
    with open(out, 'w') as f:
        for t in sorted(rows):
            v = [x for p in sorted(rows[t]) for x in rows[t][p]]
            assert len(v) == 38, (t, len(v))
            f.write(' '.join('%.9g' % x for x in v) + '\n')
    print(f'{len(rows)} windows written to {out}')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--decode']:
        decode(sys.argv[2], sys.argv[3])
    else:
        header(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '../../../kits/offline_kit/data'))
