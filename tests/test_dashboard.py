"""Every page renders without an exception."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("page", ["Overview", "Customer explorer", "What-if",
                                  "Campaign planner", "Model"])
def test_page_renders(page):
    app = AppTest.from_file("../dashboard/app.py", default_timeout=90).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception and not app.error
