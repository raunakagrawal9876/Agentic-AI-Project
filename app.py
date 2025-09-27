# Streamlit application for customer feedback analysis

import streamlit as st
import re, json, random
from typing import Dict, Any, Optional
import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import nltk; nltk.download("vader_lexicon")
from nltk.sentiment import SentimentIntensityAnalyzer
import torch
from transformers import pipeline
