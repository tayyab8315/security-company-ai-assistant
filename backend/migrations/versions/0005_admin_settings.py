"""Phase 7+ Module D: admin_settings table (model/prompt configuration)."""
from alembic import op
import sqlalchemy as sa

revision = "0005_admin_settings"
down_revision = "0004_phase5_chat"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "admin_settings",
        sa.Column("key", sa.String(120), primary_key=True),
        sa.Column("value", sa.String(4000), nullable=False),
        sa.Column("updated_by", sa.String(320), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("admin_settings")
