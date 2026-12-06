"""InferScout command line: `python -m inferscout <command>`. Commands: recommend."""

import argparse
import sys

from inferscout.recommender import quick


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m inferscout", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    quick.add_parser(sub)
    a = p.parse_args(argv)
    text, code = a.func(a)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
