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
