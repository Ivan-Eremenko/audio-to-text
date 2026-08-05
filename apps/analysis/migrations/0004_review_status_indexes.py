from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("analysis", "0003_alter_entitymention_adjudication_status_and_more"),
    ]

    operations = [
        migrations.AddIndex(
            model_name="meetinganalysisstate",
            index=models.Index(fields=["ner_status"], name="analysis_state_ner_idx"),
        ),
        migrations.AddIndex(
            model_name="entitymention",
            index=models.Index(
                fields=["meeting", "needs_human_review"],
                name="mention_meeting_review_idx",
            ),
        ),
        migrations.AddIndex(
            model_name="entitymention",
            index=models.Index(
                fields=["adjudication_status"],
                name="mention_adjudication_idx",
            ),
        ),
        migrations.AddIndex(
            model_name="entitymention",
            index=models.Index(fields=["is_gold"], name="mention_is_gold_idx"),
        ),
    ]
