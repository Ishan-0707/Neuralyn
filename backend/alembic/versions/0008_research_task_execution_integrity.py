"""Fence research tasks and provider attempts to active execution leases."""

from alembic import op
import sqlalchemy as sa


revision = "0008_research_exec_integrity"
down_revision = "0007_research_tasks"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "research_tasks",
        sa.Column("execution_id", sa.String(length=36), nullable=True),
    )
    op.add_column(
        "research_tasks",
        sa.Column("execution_generation", sa.Integer(), nullable=True),
    )
    op.add_column(
        "research_tasks",
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
    )

    bind = op.get_bind()
    bind.execute(
        sa.text(
            "UPDATE research_tasks "
            "SET status = 'pending', error_message = "
            "'Execution interrupted during migration; provider outcome may be unknown.' "
            "WHERE status = 'running'"
        )
    )
    bind.execute(
        sa.text(
            "UPDATE research_tasks "
            "SET attempt_count = COALESCE(("
            "SELECT MAX(research_task_attempts.attempt_number) "
            "FROM research_task_attempts "
            "WHERE research_task_attempts.session_id = research_tasks.session_id "
            "AND research_task_attempts.plan_id = research_tasks.plan_id "
            "AND research_task_attempts.task_id = research_tasks.task_id"
            "), 0)"
        )
    )
    bind.execute(
        sa.text(
            "UPDATE research_task_attempts "
            "SET status = 'interrupted', outcome_unknown = TRUE, "
            "completed_at = CURRENT_TIMESTAMP "
            "WHERE status = 'started'"
        )
    )

    with op.batch_alter_table("research_tasks") as batch_op:
        batch_op.create_check_constraint(
            "ck_research_tasks_execution_owner_pair",
            "(execution_id IS NULL AND execution_generation IS NULL) OR "
            "(execution_id IS NOT NULL AND execution_generation IS NOT NULL)",
        )
        batch_op.create_check_constraint(
            "ck_research_tasks_running_has_owner",
            "status != 'running' OR "
            "(execution_id IS NOT NULL AND execution_generation IS NOT NULL)",
        )
        batch_op.create_check_constraint(
            "ck_research_tasks_attempt_count",
            "attempt_count >= 0",
        )
    op.create_index(
        "ix_research_tasks_execution_owner",
        "research_tasks",
        ["session_id", "plan_id", "execution_generation"],
    )

    op.add_column(
        "research_task_attempts",
        sa.Column("execution_id", sa.String(length=36), nullable=True),
    )
    op.add_column(
        "research_task_attempts",
        sa.Column("execution_generation", sa.Integer(), nullable=True),
    )
    bind.execute(
        sa.text(
            "UPDATE research_task_attempts "
            "SET execution_id = '00000000-0000-0000-0000-000000000000', "
            "execution_generation = 0 "
            "WHERE execution_id IS NULL OR execution_generation IS NULL"
        )
    )
    with op.batch_alter_table("research_task_attempts") as batch_op:
        batch_op.alter_column(
            "execution_id",
            existing_type=sa.String(length=36),
            nullable=False,
        )
        batch_op.alter_column(
            "execution_generation",
            existing_type=sa.Integer(),
            nullable=False,
        )

    op.create_index(
        "uq_research_task_attempts_one_open",
        "research_task_attempts",
        ["session_id", "plan_id", "task_id"],
        unique=True,
        postgresql_where=sa.text("status = 'started'"),
        sqlite_where=sa.text("status = 'started'"),
    )


def downgrade():
    op.drop_index(
        "uq_research_task_attempts_one_open",
        table_name="research_task_attempts",
    )
    with op.batch_alter_table("research_task_attempts") as batch_op:
        batch_op.drop_column("execution_generation")
        batch_op.drop_column("execution_id")
    op.drop_index(
        "ix_research_tasks_execution_owner",
        table_name="research_tasks",
    )
    with op.batch_alter_table("research_tasks") as batch_op:
        batch_op.drop_constraint(
            "ck_research_tasks_attempt_count",
            type_="check",
        )
        batch_op.drop_constraint(
            "ck_research_tasks_running_has_owner",
            type_="check",
        )
        batch_op.drop_constraint(
            "ck_research_tasks_execution_owner_pair",
            type_="check",
        )
        batch_op.drop_column("attempt_count")
        batch_op.drop_column("execution_generation")
        batch_op.drop_column("execution_id")
