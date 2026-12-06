from microgpt_name_gen.example import hello


def test_hello() -> None:
    assert hello("World") == "Hello World!"
