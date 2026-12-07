import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Fresh SQLite database, in-memory checkpointer and offline LLM provider for every test."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("CRE_CHECKPOINT_PATH", ":memory:")
    monkeypatch.setenv("CRE_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CRE_LLM_PROVIDER", "heuristic")
    monkeypatch.delenv("CRE_BOOTSTRAP_ADMIN_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setenv("CRE_INLINE_WORKER", "0")
    from cre import config, db
    from cre.graphs import runner
    from cre.tools import address

    config.reset_settings()
    db.reset_engines()
    runner.reset_runtime()
    address.clear_index()
    from cre.seed import seed_all

    seed_all()
    yield tmp_path
    db.reset_engines()
    runner.reset_runtime()


@pytest.fixture
def make_pdf(tmp_path):
    from scripts.generate_leases import pdf

    def _make(pages: list[list[str]], name: str = "lease.pdf") -> Path:
        path = tmp_path / name
        pdf(path, pages)
        return path

    return _make


FORMAL_PAGES = [
    [
        "LEASE AGREEMENT",
        'THIS LEASE is made as of March 1, 2025 between 1310 Park Owner LLC ("Landlord") and Acme Analytics ("Tenant").',
        '1. PREMISES. Landlord hereby leases to Tenant the entire sixth floor (the "Premises") of the building located at '
        "1310 Park Avenue, New York, New York 10036, containing approximately 20,000 rentable square feet.",
    ],
    [
        '2. TERM. The term of this Lease shall be ten (10) years commencing on March 1, 2025 (the "Commencement Date").',
        "3. BASE RENT. Tenant shall pay annual base rent of $1,600,000.00, payable in equal monthly installments, "
        "which equals $80.00 per rentable square foot per annum.",
        "OPERATING EXPENSES. This is a gross lease; Base Rent includes Tenant's share of real estate taxes.",
    ],
    [
        "4. FREE RENT. Base Rent shall be abated for the first six (6) months of the Term.",
        "5. TENANT IMPROVEMENT ALLOWANCE. Landlord shall contribute $60.00 per rentable square foot "
        '(the "TI Allowance") toward the cost of Tenant\'s initial improvements.',
    ],
]
