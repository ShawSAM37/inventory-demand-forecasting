from datetime import date

import pytest

from inventory_forecast.db import init_db, make_engine, make_session_factory, session_scope
from inventory_forecast.models import Product
from inventory_forecast.simulate import CATALOG, seed_database

SMALL_CATALOG = [s for s in CATALOG if s.code in {"BIT-076", "OIL-H20", "HSE-12"}]


@pytest.fixture
def engine(tmp_path):
    eng = make_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    init_db(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def factory(engine):
    return make_session_factory(engine)


@pytest.fixture
def session(factory):
    s = factory()
    yield s
    s.rollback()
    s.close()


@pytest.fixture
def product(session):
    p = Product(
        product_code="TEST-1",
        name="Test item",
        category="Test",
        uom="EA",
        demand_profile="steady",
        unit_cost=10.0,
        lead_time_days=7,
        shelf_life_days=None,
    )
    session.add(p)
    session.commit()
    return p


@pytest.fixture(scope="session")
def seeded_engine(tmp_path_factory):
    """A small simulated warehouse shared by the slower tests (read-only use)."""
    path = tmp_path_factory.mktemp("seeded") / "wms.db"
    eng = make_engine(f"sqlite:///{path.as_posix()}")
    init_db(eng)
    with session_scope(make_session_factory(eng)) as s:
        seed_database(s, end_date=date(2025, 7, 31), days=420, seed=7, catalog=SMALL_CATALOG)
    yield eng
    eng.dispose()
