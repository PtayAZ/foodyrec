"""Start the Streamlit demo if Streamlit is installed; otherwise explain how to install it."""
import importlib.util
import subprocess
import sys

from foodyrec.paths import CODE_ROOT


def main():
    if importlib.util.find_spec('streamlit') is None:
        print('Streamlit is not installed in this interpreter (' + sys.executable + ').\n'
              'Install it into the model environment, then rerun:\n'
              '  .venv-models\\Scripts\\python.exe -m pip install -r requirements\\demo.txt\n'
              'Without Streamlit the same recommendations are available via: run.cmd recommend --help', file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, '-X', 'utf8', '-m', 'streamlit', 'run',
                            str(CODE_ROOT / 'app' / 'streamlit_app.py'), *sys.argv[1:]],
                           cwd=CODE_ROOT)


if __name__ == '__main__':
    raise SystemExit(main())
