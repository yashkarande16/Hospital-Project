"""Run with python test_project.py after generating costs.csv."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from generate_data import CSV, RULES, SOURCES, generate, reference

data = pd.read_csv(CSV)
assert len(SOURCES) == 90 and SOURCES.source.str.startswith("https://").all()
assert not SOURCES.duplicated(["hospital", "treatment"]).any()
assert reference("Normal delivery", "Inamdar Multispeciality Hospital",
                 "Private", 2) == 59000
pd.testing.assert_frame_equal(data, generate())
assert len(data) == 15000 and data.total_cost.min() > 0
assert data.groupby("treatment").size().eq(1000).all()
assert data.groupby("hospital").size().eq(2500).all()
assert set(data.groupby(["hospital", "treatment"]).size()) == {166, 167}

app = AppTest.from_file(str(Path(__file__).with_name("app.py")))
app.run(timeout=120)
for name, (_, a, b, d, e) in RULES.items():
    app.selectbox[0].select(name).run()
    if "delivery" in name:
        assert app.info and len(app.get("html")) == 1
        app.checkbox[0].check().run()
    for age, stay in [(a, d), (b, e)]:
        app.number_input[0].set_value(age)
        app.number_input[1].set_value(stay)
        app.radio[0].set_value("Yes" if age == b else "No").run()
        if stay:
            app.selectbox[1].select("Private" if age == b else "General").run()
        else:
            assert app.selectbox[1].value == "Day care"
        assert not app.exception and not app.warning
        html = app.get("html")[-1].proto.body
        import re
        prices = [int(p.replace(",", "")) for p in re.findall(r"<b>₹([0-9,]+)", html)]
        assert len(prices) == 6 and prices == sorted(prices) and prices[0] > 0
        assert f"savings across simulations · ₹{prices[-1] - prices[0]:,}" in html
        if not stay and name == "Cataract surgery":
            assert len(set(prices)) == 1
    for index, value in [(0, a - 1), (0, b + 1), (1, -1), (1, e + 1)]:
        app.number_input[index].set_value(value).run()
        assert app.warning and not app.exception
        app.number_input[index].set_value([a, d][index]).run()
    print(name, "passed")
