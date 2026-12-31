"""Top-K recommendations from the command line (no Streamlit needed).

  run.cmd recommend --user 5 --model popularity --k 10
  run.cmd recommend --user 5 --model artifacts/trained_tmlp_static_1c0b70600a3b78a1_5faed12152e3
  run.cmd recommend --list-models
  run.cmd recommend --k 10 --filter-districts 12          (no --user: cold-start popularity)
  run.cmd recommend --liked 3,17 --k 10                    (cold-start content similarity)
"""
import argparse
from pathlib import Path

from foodyrec.scope import add_scope_arguments, parse_ids, scope_from_args
from foodyrec.serving.recommender import Recommender, to_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--protocol', choices=['static', 'temporal'], default='static')
    parser.add_argument('--user', type=int, help='User index in the dataset (id_maps order).')
    parser.add_argument('--model', default='popularity', help='popularity, graph, or an artifact path from --list-models.')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--filter-districts', help='Comma-separated district IDs to keep at inference time.')
    parser.add_argument('--liked', help='Comma-separated item indices liked by a new visitor (not stored).')
    parser.add_argument('--list-models', action='store_true')
    args = parser.parse_args(argv)
    rec = Recommender(scope_from_args(args), args.protocol, args.dataset)
    if args.list_models:
        for option in rec.models():
            print(f"{option['key']}\n    {option['label']}")
        return 0
    result = rec.recommend(args.user, args.model.replace('\\', '/'), args.k,
                           parse_ids(args.filter_districts) if args.filter_districts else None,
                           [int(x) for x in args.liked.split(',')] if args.liked else None)
    print(to_json(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
