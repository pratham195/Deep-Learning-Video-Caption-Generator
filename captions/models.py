from django.db import models


class VideoCaption(models.Model):
    video_name = models.CharField(max_length=255)
    caption = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.video_name} — {self.caption[:50]}"