"""Enforce that conversations and projects share a session."""

from alembic import op
import sqlalchemy as sa


revision = "0006_project_session_integrity"
down_revision = "0005_research_projects"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    projects = sa.table(
        "projects",
        sa.column("id", sa.Integer()),
        sa.column("session_id", sa.String(length=36)),
    )
    conversations = sa.table(
        "conversations",
        sa.column("session_id", sa.String(length=36)),
        sa.column("project_id", sa.Integer()),
    )
    invalid_assignments = bind.execute(
        sa.select(sa.func.count())
        .select_from(
            conversations.outerjoin(
                projects,
                sa.and_(
                    projects.c.id == conversations.c.project_id,
                    projects.c.session_id == conversations.c.session_id,
                ),
            )
        )
        .where(projects.c.id.is_(None))
    ).scalar_one()
    if invalid_assignments:
        raise RuntimeError(
            "Cannot add session/project integrity constraint: "
            f"{invalid_assignments} conversation(s) reference a project owned by another session."
        )

    op.create_index(
        "uq_projects_session_project_id",
        "projects",
        ["session_id", "id"],
        unique=True,
    )
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.drop_constraint(
            "fk_conversations_project_id_projects",
            type_="foreignkey",
        )
        batch_op.create_foreign_key(
            "fk_conversations_session_project",
            "projects",
            ["session_id", "project_id"],
            ["session_id", "id"],
            ondelete="RESTRICT",
        )


def downgrade():
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.drop_constraint(
            "fk_conversations_session_project",
            type_="foreignkey",
        )
        batch_op.create_foreign_key(
            "fk_conversations_project_id_projects",
            "projects",
            ["project_id"],
            ["id"],
            ondelete="RESTRICT",
        )
    op.drop_index("uq_projects_session_project_id", table_name="projects")
