import pandas as pd
import numpy as np
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Load data ────────────────────────────────────────────
df = pd.read_csv('/workspace/fraud-detection/data/processed/creditcard_clean.csv')
network = pd.read_csv('/workspace/fraud-detection/reports/network_anomalies.csv')

fraud = df[df['Class'] == 1]
legit = df[df['Class'] == 0]
df['Hour'] = (df['Time'] / 3600) % 24

# Model comparison data
model_data = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'Bayesian (PyMC)'],
    'AUC_ROC': [0.9718, 0.9733, 0.9810, 0.9730],
    'Precision': [0.0539, 0.8557, 0.7658, 0.96],
    'Recall': [0.9082, 0.8469, 0.8673, 0.84],
    'F1': [0.1018, 0.8513, 0.8134, 0.90],
})

# ── App ───────────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])

# ── Layout ────────────────────────────────────────────────
app.layout = dbc.Container([

    # Header
    dbc.Row([
        dbc.Col([
            html.H1("🔍 Fraud Detection Dashboard", className="text-center mt-4 mb-1"),
            html.P("WebIQ Analytics — 8-Week Fraud Detection Project", className="text-center text-muted mb-4"),
        ])
    ]),

    # KPI Cards
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H4("284,807", className="card-title text-primary"),
                html.P("Total Transactions", className="card-text text-muted"),
            ])
        ]), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H4("492", className="card-title text-danger"),
                html.P("Fraud Cases", className="card-text text-muted"),
            ])
        ]), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H4("0.172%", className="card-title text-warning"),
                html.P("Fraud Rate", className="card-text text-muted"),
            ])
        ]), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H4("0.9810", className="card-title text-success"),
                html.P("Best AUC-ROC (XGBoost)", className="card-text text-muted"),
            ])
        ]), width=3),
    ], className="mb-4"),

    # Row 1: Class distribution + Amount distribution
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Transaction Class Distribution"),
                dbc.CardBody(dcc.Graph(id='class-dist'))
            ])
        ], width=4),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Transaction Amount: Fraud vs Legitimate"),
                dbc.CardBody(dcc.Graph(id='amount-dist'))
            ])
        ], width=8),
    ], className="mb-4"),

    # Row 2: Fraud by hour + Model comparison
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Fraud Rate by Hour of Day"),
                dbc.CardBody(dcc.Graph(id='fraud-hour'))
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Model Performance Comparison"),
                dbc.CardBody(dcc.Graph(id='model-comparison'))
            ])
        ], width=6),
    ], className="mb-4"),

    # Row 3: Network anomalies
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Network Anomaly Detection — Bytes Sent vs Packets"),
                dbc.CardBody(dcc.Graph(id='network-anomalies'))
            ])
        ], width=8),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Network Detection Results"),
                dbc.CardBody([
                    html.H4("520", className="text-primary mt-2"),
                    html.P("Total log entries", className="text-muted"),
                    html.H4("26", className="text-danger"),
                    html.P("Flagged anomalies", className="text-muted"),
                    html.H4("100%", className="text-success"),
                    html.P("Recall (no missed attacks)", className="text-muted"),
                    html.H4("77%", className="text-warning"),
                    html.P("Precision", className="text-muted"),
                ])
            ])
        ], width=4),
    ], className="mb-4"),

    # Row 4: Feature importance (V features)
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Top PCA Features — Mean Absolute Value (Fraud vs Legitimate)"),
                dbc.CardBody(dcc.Graph(id='feature-importance'))
            ])
        ], width=12),
    ], className="mb-4"),

], fluid=True)


# ── Callbacks ─────────────────────────────────────────────

@app.callback(Output('class-dist', 'figure'), Input('class-dist', 'id'))
def class_dist(_):
    fig = go.Figure(go.Pie(
        labels=['Legitimate', 'Fraud'],
        values=[len(legit), len(fraud)],
        hole=0.4,
        marker_colors=['#2E75B6', '#E74C3C'],
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        showlegend=True,
        margin=dict(t=20, b=20),
    )
    return fig


@app.callback(Output('amount-dist', 'figure'), Input('amount-dist', 'id'))
def amount_dist(_):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=legit['Amount'].clip(upper=500),
        name='Legitimate', nbinsx=60,
        marker_color='#2E75B6', opacity=0.7
    ))
    fig.add_trace(go.Histogram(
        x=fraud['Amount'].clip(upper=500),
        name='Fraud', nbinsx=60,
        marker_color='#E74C3C', opacity=0.7
    ))
    fig.update_layout(
        barmode='overlay',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        xaxis_title='Amount (£)',
        yaxis_title='Count',
        margin=dict(t=20, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    return fig


@app.callback(Output('fraud-hour', 'figure'), Input('fraud-hour', 'id'))
def fraud_hour(_):
    hourly_fraud = df[df['Class']==1].groupby(df['Hour'].astype(int)).size()
    hourly_legit = df[df['Class']==0].groupby(df['Hour'].astype(int)).size()
    hourly_rate = (hourly_fraud / (hourly_fraud + hourly_legit) * 100).fillna(0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hourly_rate.index, y=hourly_rate.values,
        fill='tozeroy', mode='lines+markers',
        line=dict(color='#E74C3C', width=2),
        fillcolor='rgba(231,76,60,0.2)',
        name='Fraud Rate %'
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        xaxis_title='Hour of Day',
        yaxis_title='Fraud Rate (%)',
        margin=dict(t=20, b=40),
    )
    return fig


@app.callback(Output('model-comparison', 'figure'), Input('model-comparison', 'id'))
def model_comparison(_):
    fig = go.Figure()
    metrics = ['AUC_ROC', 'Precision', 'Recall', 'F1']
    colors = ['#2E75B6', '#E74C3C', '#27AE60', '#F39C12']

    for metric, color in zip(metrics, colors):
        fig.add_trace(go.Bar(
            name=metric.replace('_', '-'),
            x=model_data['Model'],
            y=model_data[metric],
            marker_color=color,
        ))

    fig.update_layout(
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        yaxis=dict(range=[0, 1.1]),
        margin=dict(t=20, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    return fig


@app.callback(Output('network-anomalies', 'figure'), Input('network-anomalies', 'id'))
def network_anomalies(_):
    colors = network['is_anomaly'].map({0: '#2E75B6', 1: '#E74C3C'})
    labels = network['is_anomaly'].map({0: 'Normal', 1: 'Anomaly'})

    fig = go.Figure()
    for anomaly, color, label in [(0, '#2E75B6', 'Normal'), (1, '#E74C3C', 'Anomaly')]:
        mask = network['is_anomaly'] == anomaly
        fig.add_trace(go.Scatter(
            x=network[mask]['packets'],
            y=network[mask]['bytes_sent'],
            mode='markers',
            name=label,
            marker=dict(color=color, size=6, opacity=0.7),
            text=network[mask]['src_ip'],
        ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        xaxis_title='Packets',
        yaxis_title='Bytes Sent',
        margin=dict(t=20, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    return fig


@app.callback(Output('feature-importance', 'figure'), Input('feature-importance', 'id'))
def feature_importance(_):
    features = [f'V{i}' for i in range(1, 29)]
    fraud_means = fraud[features].abs().mean()
    legit_means = legit[features].abs().mean()
    diff = (fraud_means - legit_means).sort_values(ascending=False)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=diff.index, y=diff.values,
        marker_color=['#E74C3C' if v > 0 else '#2E75B6' for v in diff.values],
        name='Fraud - Legitimate mean absolute value'
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        xaxis_title='Feature',
        yaxis_title='Difference in Mean |Value|',
        margin=dict(t=20, b=40),
    )
    return fig


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8051, debug=False)
