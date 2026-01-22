"""
URL Configuration for Movie Recommendation System (DEMO MODE)
"""
from django.urls import path
from . import views

app_name = 'recommender'

urlpatterns = [
    # Main UI
    path('', views.main, name='main'),

    # API endpoints
    path('api/search/', views.search_movies, name='search_movies'),
    path('api/model-status/', views.model_status, name='model_status'),
]
