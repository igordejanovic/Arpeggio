from io import StringIO

from arpeggio import EOF, ParserPython, RegExMatch


def test_debug_trace_reports_line_and_column(monkeypatch, tmp_path):
    # Keep the debug-mode graph exports out of the working directory.
    monkeypatch.chdir(tmp_path)

    def tail():
        return ["wrong", RegExMatch(r"\d+"), "yes"], RegExMatch(r"\d+")

    def root():
        return "first", [(tail, "no"), tail], EOF

    trace = StringIO()
    parser = ParserPython(root, debug=True, memoization=True, file=trace)
    parser.parse("first\n  yes 42")

    output = trace.getvalue()
    assert "Matching rule tail=Sequence in root at position 5 (line 1, col 6)" in output
    assert "Try match rule StrMatch(yes) in tail at position 8 (line 2, col 3)" in output
    assert "No match 'wrong' at 8 (line 2, col 3)" in output
    assert "NoMatch at 8 (line 2, col 3)" in output
    assert "Match 'yes' at 8 (line 2, col 3)" in output
    assert "Match '42' at 12 (line 2, col 7)" in output
    assert "Cache hit for [tail=Sequence, 5 (line 1, col 6)]" in output
    assert "new_pos=14 (line 2, col 9)" in output
    assert "Matched rule tail=Sequence at position 14 (line 2, col 9)" in output
    assert "Matched rule root=Sequence in root at position 14 (line 2, col 9)" in output
