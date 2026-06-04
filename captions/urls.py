from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path("analytics/", views.analytics, name="analytics"),
    path('generate/', views.generate, name='generate'),
]