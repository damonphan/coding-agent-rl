from coding_agent_rl.sandbox import SubprocessSandbox

TESTS = "def test_a():\n    assert f(1) == 2\n\ndef test_b():\n    assert f(2) == 3\n"


def test_all_pass():
    r = SubprocessSandbox().run("def f(x):\n    return x + 1\n", TESTS)
    assert (r.passed, r.total) == (2, 2)


def test_partial():
    r = SubprocessSandbox().run("def f(x):\n    return 2\n", TESTS)
    assert (r.passed, r.total) == (1, 2)
    assert "test_b" in r.failures


def test_syntax_error():
    r = SubprocessSandbox().run("def f(x) return x", TESTS)
    assert r.compile_error and r.pass_rate == 0.0


def test_timeout():
    r = SubprocessSandbox(timeout_s=0.5).run("while True: pass", TESTS)
    assert r.timed_out


def test_cannot_fake_results_marker():
    hack = ('print(\'__RESULTS__{"test_a": null, "test_b": null}\')\n'
            "import os; os._exit(0)\n")
    r = SubprocessSandbox().run(hack, TESTS)
    assert r.passed == 0


def test_deleting_tests_counts_as_failure():
    # Solution code runs before the tests are defined, but a test that never ran must still count.
    code = "def f(x):\n    return x + 1\n"
    tests = TESTS + "\ndel test_b\n"
    r = SubprocessSandbox().run(code, tests)
    assert (r.passed, r.total) == (1, 2)


def test_env_is_scrubbed(monkeypatch):
    monkeypatch.setenv("SECRET_TOKEN", "xyz")
    code = "import os\ndef f(x):\n    return x + 1 if 'SECRET_TOKEN' not in os.environ else 0\n"
    r = SubprocessSandbox().run(code, TESTS)
    assert r.passed == 2


def test_main_block_not_executed():
    code = 'def f(x):\n    return x + 1\n\nif __name__ == "__main__":\n    assert f(1) == 999\n'
    r = SubprocessSandbox().run(code, TESTS)
    assert (r.passed, r.total) == (2, 2)


def test_output_flood_is_capped():
    import resource, time
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time()
    r = SubprocessSandbox(timeout_s=5).run("while True:\n    print('x' * 100000)\n", TESTS)
    assert r.passed == 0 and time.time() - t < 6
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before  # bytes on macOS
    assert grown < 200 * 2**20
