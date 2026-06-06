from django.db import models

class SecurityEvent(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    event_type = models.CharField(max_length=50, default="Anomaly")
    description = models.TextField()
    # Later, we will add an image field here to save the snapshot!

    def __str__(self):
        return f"{self.timestamp.strftime('%H:%M:%S')} - {self.event_type}"