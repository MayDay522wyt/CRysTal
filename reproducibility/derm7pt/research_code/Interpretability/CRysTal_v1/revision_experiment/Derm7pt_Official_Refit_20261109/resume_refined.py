"""Resume with the existing stricter solver for the identical convex objective."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def main():
    worker=module('official_refit_locked_worker',HERE/'run.py')
    source=worker.RANK/'continue_rank_fit.py'
    refinement=module('official_refit_same_objective_refinement',source)
    lockfile=HERE/'numerical_refinement_lock.json'
    expected={str(path):worker.d.sha(path) for path in [Path(__file__),source,HERE/'run.py',HERE/'input_lock.json']}
    if lockfile.exists():
        assert json.loads(lockfile.read_text())==expected
    else:
        lockfile.write_text(json.dumps(expected,indent=2))
    worker.solve=refinement.refined_solve
    original_evaluate=worker.evaluate
    def checked_evaluate(*args,**kwargs):
        worker.d.check_hashes(lockfile)
        return original_evaluate(*args,**kwargs)
    worker.evaluate=checked_evaluate
    worker.main()
    worker.d.check_hashes(lockfile)


if __name__=='__main__':main()
