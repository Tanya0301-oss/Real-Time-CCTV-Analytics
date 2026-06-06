from django.contrib import admin
from django.urls import path
from monitor.views import (
    video_feed, dashboard, upload_image, upload_video,
    events_json, api_scan, api_set_mode, api_config,
)

urlpatterns = [
    path('admin/',          admin.site.urls),
    path('video_feed/',     video_feed,    name='video_feed'),
    path('upload/',         upload_image,  name='upload_image'),
    path('upload_video/',   upload_video,  name='upload_video'),
    path('events/json/',    events_json,   name='events_json'),
    path('api/scan/',       api_scan,      name='api_scan'),
    path('api/set-mode/',   api_set_mode,  name='api_set_mode'),
    path('api/config/',     api_config,    name='api_config'),
    path('',                dashboard,     name='dashboard'),
]