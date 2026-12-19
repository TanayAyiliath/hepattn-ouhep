"""cmp jobs only (on PYTHONPATH via cmp_job.sbatch): the mamba env has an editable (scikit-build-core) install of hepattn
whose ScikitBuildRedirectingFinder sits at the front of sys.meta_path and maps `hepattn` to ~/hepattn-mamba/src, ahead
of PYTHONPATH. Make that finder decline `hepattn` / `hepattn.*` so the pinned ~/hepattn-cmp/src on PYTHONPATH is used.
Everything else it maps (lap1015, a compiled dependency) is left unchanged. The env itself is not modified."""
import sys

for _f in sys.meta_path:
    if type(_f).__name__ == "ScikitBuildRedirectingFinder":
        _orig = _f.find_spec

        def _find_spec(fullname, path=None, target=None, _o=_orig):
            if fullname == "hepattn" or fullname.startswith("hepattn."):
                return None
            return _o(fullname, path, target)

        _f.find_spec = _find_spec
