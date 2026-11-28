"""Add session-scoped research projects and assign existing conversations."""

from datetime import datetime, timezone

from alembic import op
import sqlalchemy as sa


revision = "0005_research_projects"
down_revision = "0004_rate_limits"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "projects",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("session_id", "name", name="uq_projects_session_name"),
    )
    op.create_index("ix_projects_id", "projects", ["id"])
    op.create_index("ix_projects_session_id", "projects", ["session_id"])

    op.add_column("conversations", sa.Column("project_id", sa.Integer(), nullable=True))
    bind = op.get_bind()
    projects = sa.table(
        "projects",
        sa.column("id", sa.Integer()),
        sa.column("session_id", sa.String()),
        sa.column("name", sa.String()),
        sa.column("description", sa.Text()),
        sa.column("created_at", sa.DateTime()),
        sa.column("updated_at", sa.DateTime()),
    )
    conversations = sa.table(
        "conversations",
        sa.column("session_id", sa.String()),
        sa.column("project_id", sa.Integer()),
    )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    session_ids = bind.execute(
        sa.select(conversations.c.session_id).distinct()
    ).scalars()
    for session_id in session_ids:
        bind.execute(
            sa.insert(projects).values(
                session_id=session_id,
                name="General Research",
                description="Default workspace for existing conversations.",
                created_at=now,
                updated_at=now,
            )
        )
        project_id = bind.execute(
            sa.select(projects.c.id).where(
                projects.c.session_id == session_id,
                projects.c.name == "General Research",
            )
        ).scalar_one()
        bind.execute(
            sa.update(conversations)
            .where(
                conversations.c.session_id == session_id,
                conversations.c.project_id.is_(None),
            )
            .values(project_id=project_id)
        )

    with op.batch_alter_table("conversations") as batch_op:
        batch_op.create_foreign_key(
            "fk_conversations_project_id_projects",
            "projects",
            ["project_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        batch_op.alter_column("project_id", existing_type=sa.Integer(), nullable=False)
    op.create_index("ix_conversations_project_id", "conversations", ["project_id"])


def downgrade():
    op.drop_index("ix_conversations_project_id", table_name="conversations")
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.drop_constraint(
            "fk_conversations_project_id_projects",
            type_="foreignkey",
        )
        batch_op.drop_column("project_id")
    op.drop_index("ix_projects_session_id", table_name="projects")
    op.drop_index("ix_projects_id", table_name="projects")
    op.drop_table("projects")
