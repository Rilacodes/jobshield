from src.memory import release_memory


def test_release_memory_runs_on_any_platform():
    release_memory()  # must never raise, on Linux, macOS or Windows
