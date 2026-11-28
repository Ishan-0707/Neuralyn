"""Persist reviewed research plans, tasks, dependencies, and task attempts."""

from alembic import op
import sqlalchemy as sa


revision = "0007_research_tasks"
down_revision = "0006_project_session_integrity"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.create_unique_constraint(
            "uq_conversations_session_id_project_id_id",
            ["session_id", "id", "project_id"],
        )

    op.create_table(
        "research_plans",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("status", sa.String(length=16), server_default="draft", nullable=False),
        sa.Column("content_digest", sa.String(length=64), nullable=False),
        sa.Column("approved_version", sa.Integer(), nullable=True),
        sa.Column("approved_digest", sa.String(length=64), nullable=True),
        sa.Column("execution_id", sa.String(length=36), nullable=True),
        sa.Column("execution_generation", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("pause_requested", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('draft', 'approved', 'running', 'paused', 'completed', 'failed')",
            name="ck_research_plans_status",
        ),
        sa.CheckConstraint("version >= 1", name="ck_research_plans_version"),
        sa.CheckConstraint(
            "execution_generation >= 0",
            name="ck_research_plans_execution_generation",
        ),
        sa.CheckConstraint(
            "(approved_version IS NULL AND approved_digest IS NULL) OR "
            "(approved_version IS NOT NULL AND approved_digest IS NOT NULL)",
            name="ck_research_plans_approval_pair",
        ),
        sa.CheckConstraint(
            "status NOT IN ('approved', 'running', 'paused', 'completed') OR "
            "(approved_version IS NOT NULL AND approved_digest IS NOT NULL)",
            name="ck_research_plans_approved_state",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "conversation_id", "project_id"],
            [
                "conversations.session_id",
                "conversations.id",
                "conversations.project_id",
            ],
            name="fk_research_plans_session_conversation_project",
            ondelete="CASCADE",
            onupdate="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "session_id",
            "id",
            name="uq_research_plans_session_id_id",
        ),
    )
    op.create_index(
        "ix_research_plans_session_updated",
        "research_plans",
        ["session_id", "updated_at"],
    )

    op.create_table(
        "research_tasks",
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("task_id", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("objective", sa.Text(), nullable=False),
        sa.Column("search_query", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), server_default="pending", nullable=False),
        sa.Column("result_json", sa.JSON(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_research_tasks_status",
        ),
        sa.CheckConstraint(
            "status != 'completed' OR result_json IS NOT NULL",
            name="ck_research_tasks_completed_has_result",
        ),
        sa.CheckConstraint("position >= 0", name="ck_research_tasks_position"),
        sa.ForeignKeyConstraint(
            ["session_id", "plan_id"],
            ["research_plans.session_id", "research_plans.id"],
            name="fk_research_tasks_session_plan",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("plan_id", "task_id"),
        sa.UniqueConstraint(
            "session_id",
            "plan_id",
            "task_id",
            name="uq_research_tasks_session_plan_task",
        ),
    )
    op.create_index(
        "ix_research_tasks_session_plan_position",
        "research_tasks",
        ["session_id", "plan_id", "position"],
    )

    op.create_table(
        "research_task_dependencies",
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("task_id", sa.String(length=64), nullable=False),
        sa.Column("depends_on_task_id", sa.String(length=64), nullable=False),
        sa.CheckConstraint(
            "task_id != depends_on_task_id",
            name="ck_research_task_dependencies_not_self",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_research_task_dependencies_task",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "plan_id", "depends_on_task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_research_task_dependencies_dependency",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "session_id",
            "plan_id",
            "task_id",
            "depends_on_task_id",
        ),
    )
    op.create_index(
        "ix_research_task_dependencies_task",
        "research_task_dependencies",
        ["session_id", "plan_id", "task_id"],
    )

    op.create_table(
        "research_task_attempts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("plan_id", sa.String(length=36), nullable=False),
        sa.Column("task_id", sa.String(length=64), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), server_default="started", nullable=False),
        sa.Column("outcome_unknown", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("response_json", sa.JSON(), nullable=True),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.current_timestamp(),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "attempt_number >= 1",
            name="ck_research_task_attempts_number",
        ),
        sa.CheckConstraint(
            "status IN ('started', 'succeeded', 'failed', 'interrupted')",
            name="ck_research_task_attempts_status",
        ),
        sa.ForeignKeyConstraint(
            ["session_id", "plan_id", "task_id"],
            [
                "research_tasks.session_id",
                "research_tasks.plan_id",
                "research_tasks.task_id",
            ],
            name="fk_research_task_attempts_task",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "session_id",
            "plan_id",
            "task_id",
            "attempt_number",
            name="uq_research_task_attempts_number",
        ),
    )
    op.create_index(
        "ix_research_task_attempts_plan_task",
        "research_task_attempts",
        ["session_id", "plan_id", "task_id"],
    )


def downgrade():
    op.drop_index(
        "ix_research_task_attempts_plan_task",
        table_name="research_task_attempts",
    )
    op.drop_table("research_task_attempts")
    op.drop_index(
        "ix_research_task_dependencies_task",
        table_name="research_task_dependencies",
    )
    op.drop_table("research_task_dependencies")
    op.drop_index(
        "ix_research_tasks_session_plan_position",
        table_name="research_tasks",
    )
    op.drop_table("research_tasks")
    op.drop_index(
        "ix_research_plans_session_updated",
        table_name="research_plans",
    )
    op.drop_table("research_plans")
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.drop_constraint(
            "uq_conversations_session_id_project_id_id",
            type_="unique",
        )
