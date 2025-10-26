from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('analyze/', views.analyze, name='analyze'),
    path('semantic_search/', views.semantic_search_view, name='semantic_search_view'),
]