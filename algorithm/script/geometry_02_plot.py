"""Project entry point for geometry.plot_specimen."""
import _bootstrap
import argparse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT/'config.py'))
    args = parser.parse_args()
    from geometry.plot_specimen import main as execute
    execute(args.config)

if __name__ == '__main__':
    main()
