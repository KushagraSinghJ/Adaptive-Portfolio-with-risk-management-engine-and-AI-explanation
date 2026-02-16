"""
AI Stock Chatbot
==================
LLM-powered conversational assistant for portfolio analysis.

Users can ask questions like:
  - "How is SPY performing?"
  - "What is the current market regime?"
  - "Should I increase my gold allocation?"
  - "Explain the Sharpe ratio"
  - "What are the risks right now?"

Supports:
  1. Hugging Face models (e.g., Mistral, Llama, Phi)
  2. Fallback: context-aware rule-based responses
"""

import numpy as np
import pandas as pd
import os
import re
from datetime import datetime
from src.utils.logger import get_logger

logger = get_logger("stock_chatbot")


class StockChatbot:
    """
    AI-powered chatbot for portfolio and stock analysis.

    Maintains conversation context with portfolio data
    and generates intelligent responses using LLM or rules.
    """

    def __init__(self, model_name=None, api_token=None):
        """
        Args:
            model_name: Hugging Face model name for text generation
            api_token: Hugging Face API token
        """
        self.model_name = model_name or os.environ.get("HF_MODEL_NAME", None)
        self.api_token = api_token or os.environ.get("HF_API_TOKEN", None)
        self.llm_pipeline = None
        self.conversation_history = []
        self.portfolio_context = {}

        self._load_model()

    def _load_model(self):
        """Attempt to load the Hugging Face text generation model."""
        if self.model_name:
            try:
                from transformers import pipeline
                self.llm_pipeline = pipeline(
                    "text-generation",
                    model=self.model_name,
                    token=self.api_token,
                    max_new_tokens=300,
                    temperature=0.7,
                    do_sample=True,
                )
                logger.info(f"Chatbot LLM loaded: {self.model_name}")
            except Exception as e:
                logger.warning(f"Could not load chatbot LLM: {e}")
                self.llm_pipeline = None
        else:
            logger.info("No LLM model configured. Using intelligent rule-based responses.")

    def set_portfolio_context(self, context):
        """
        Set the portfolio data context for informed responses.

        Args:
            context: Dict containing:
                - metrics: Performance metrics
                - current_weights: Current allocation weights
                - tickers: List of ticker symbols
                - regime: Current market regime
                - equity_curve: Equity curve data
                - sentiment: Sentiment analysis results
                - stress_results: Stress test results
                - features: Feature data
        """
        self.portfolio_context = context
        logger.info("Portfolio context updated for chatbot.")

    def chat(self, user_message):
        """
        Process user message and generate response.

        Args:
            user_message: String message from user

        Returns:
            String response from chatbot
        """
        # Store in conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now().isoformat(),
        })

        # Generate response
        if self.llm_pipeline:
            response = self._generate_llm_response(user_message)
        else:
            response = self._generate_rule_response(user_message)

        # Store response
        self.conversation_history.append({
            "role": "assistant",
            "content": response,
            "timestamp": datetime.now().isoformat(),
        })

        return response

    def _generate_llm_response(self, user_message):
        """Generate response using Hugging Face LLM."""
        try:
            system_prompt = self._build_system_prompt()
            prompt = f"""{system_prompt}

User: {user_message}
Assistant:"""

            result = self.llm_pipeline(prompt)
            generated = result[0]["generated_text"]

            # Extract response after "Assistant:"
            if "Assistant:" in generated:
                response = generated.split("Assistant:")[-1].strip()
            else:
                response = generated[len(prompt):].strip()

            # Clean up
            response = response.split("User:")[0].strip()
            if not response:
                response = self._generate_rule_response(user_message)

            return response

        except Exception as e:
            logger.warning(f"LLM generation failed: {e}")
            return self._generate_rule_response(user_message)

    def _build_system_prompt(self):
        """Build system prompt with portfolio context."""
        metrics = self.portfolio_context.get("metrics", {})
        weights = self.portfolio_context.get("current_weights", [])
        tickers = self.portfolio_context.get("tickers", [])
        regime = self.portfolio_context.get("regime", "unknown")

        prompt = """You are an expert financial AI assistant for the Adaptive Portfolio AI system.
You help users understand their portfolio performance, market conditions, and investment decisions.
Be concise, professional, and data-driven in your responses.

Current Portfolio Data:
"""
        # Add metrics
        for key, value in metrics.items():
            if isinstance(value, float):
                prompt += f"  {key}: {value:.4f}\n"

        # Add allocations
        prompt += "\nCurrent Allocations:\n"
        for i, ticker in enumerate(tickers):
            w = weights[i] if i < len(weights) else 0
            w_val = float(w) if isinstance(w, (int, float, np.floating)) else 0
            prompt += f"  {ticker}: {w_val:.1%}\n"

        # Add regime
        regime_names = {0: "Low Volatility (Bullish)", 1: "Transitional", 2: "High Volatility (Bearish)"}
        regime_desc = regime_names.get(int(regime) if isinstance(regime, (int, float)) else 0, str(regime))
        prompt += f"\nMarket Regime: {regime_desc}\n"

        return prompt

    def _generate_rule_response(self, user_message):
        """
        Generate intelligent rule-based response.

        Uses pattern matching and portfolio context to provide
        relevant, data-driven responses without requiring an LLM.
        """
        msg = user_message.lower().strip()
        metrics = self.portfolio_context.get("metrics", {})
        weights = self.portfolio_context.get("current_weights", [])
        tickers = self.portfolio_context.get("tickers", ["SPY", "AGG", "GLD"])
        regime = self.portfolio_context.get("regime", 1)
        sentiment = self.portfolio_context.get("sentiment", {})

        # ─── Greeting ─────────────────────────────────────────────────
        if any(g in msg for g in ["hello", "hi ", "hey", "help", "what can you"]):
            return self._response_greeting()

        # ─── Specific ticker query ─────────────────────────────────────
        for ticker in tickers:
            if ticker.lower() in msg:
                return self._response_ticker(ticker, msg)

        # ─── Portfolio performance ─────────────────────────────────────
        if any(w in msg for w in ["performance", "how am i doing", "returns",
                                   "how is my portfolio", "how's it going",
                                   "profit", "loss", "making money"]):
            return self._response_performance()

        # ─── Risk questions ────────────────────────────────────────────
        if any(w in msg for w in ["risk", "drawdown", "danger", "safe",
                                   "risky", "volatile", "volatility", "crash"]):
            return self._response_risk()

        # ─── Allocation questions ──────────────────────────────────────
        if any(w in msg for w in ["allocat", "weight", "position", "holding",
                                   "how much", "percentage", "breakdown"]):
            return self._response_allocation()

        # ─── Regime / market condition ─────────────────────────────────
        if any(w in msg for w in ["regime", "market condition", "bull", "bear",
                                   "trend", "market state", "economy"]):
            return self._response_regime()

        # ─── Sharpe / metrics explanation ──────────────────────────────
        if any(w in msg for w in ["sharpe", "sortino", "calmar", "cagr",
                                   "metric", "ratio", "explain"]):
            return self._response_explain_metrics(msg)

        # ─── Sentiment ────────────────────────────────────────────────
        if any(w in msg for w in ["sentiment", "news", "headline", "feeling",
                                   "mood", "opinion"]):
            return self._response_sentiment()

        # ─── Stress test ──────────────────────────────────────────────
        if any(w in msg for w in ["stress", "worst case", "crisis", "extreme",
                                   "what if", "scenario"]):
            return self._response_stress()

        # ─── Recommendation ───────────────────────────────────────────
        if any(w in msg for w in ["recommend", "should i", "suggest", "advice",
                                   "what should", "buy", "sell", "increase",
                                   "decrease", "rebalance"]):
            return self._response_recommendation()

        # ─── Comparison / benchmark ───────────────────────────────────
        if any(w in msg for w in ["compare", "benchmark", "versus", "vs",
                                   "better than", "equal weight", "60/40"]):
            return self._response_benchmark()

        # ─── Default ──────────────────────────────────────────────────
        return self._response_default(user_message)

    # ─── Response Generators ──────────────────────────────────────────

    def _response_greeting(self):
        return (
            "👋 **Hello! I'm your AI Portfolio Assistant.**\n\n"
            "I have full context of your portfolio data. You can ask me about:\n\n"
            "📊 **Performance** — \"How is my portfolio performing?\"\n"
            "🛡️ **Risk** — \"What are my risk levels?\"\n"
            "📈 **Allocations** — \"What are my current holdings?\"\n"
            "🌡️ **Market Regime** — \"What is the current market condition?\"\n"
            "💭 **Sentiment** — \"What's the news sentiment?\"\n"
            "🎯 **Specific Stocks** — \"Tell me about SPY\" or \"How is GLD doing?\"\n"
            "📖 **Explain** — \"What is Sharpe ratio?\"\n"
            "💡 **Advice** — \"Should I rebalance?\"\n\n"
            "Ask me anything! 🚀"
        )

    def _response_ticker(self, ticker, msg):
        metrics = self.portfolio_context.get("metrics", {})
        weights = self.portfolio_context.get("current_weights", [])
        tickers = self.portfolio_context.get("tickers", [])
        sentiment = self.portfolio_context.get("sentiment", {})

        idx = tickers.index(ticker) if ticker in tickers else -1
        weight = float(weights[idx]) if idx >= 0 and idx < len(weights) else 0

        # Ticker descriptions
        ticker_info = {
            "SPY": ("S&P 500 ETF", "US large-cap equities", "growth and market exposure"),
            "AGG": ("US Aggregate Bond ETF", "investment-grade bonds", "stability and income"),
            "GLD": ("Gold ETF", "gold/precious metals", "inflation hedge and safe haven"),
            "QQQ": ("Nasdaq 100 ETF", "US tech stocks", "tech growth exposure"),
            "TLT": ("Long-Term Treasury ETF", "20+ year treasuries", "interest rate sensitivity"),
            "IWM": ("Russell 2000 ETF", "US small-cap stocks", "small-cap growth"),
        }

        info = ticker_info.get(ticker, (ticker, "equity", "portfolio diversification"))

        response = f"## 📊 {ticker} — {info[0]}\n\n"
        response += f"**Asset Class:** {info[1]}\n"
        response += f"**Role:** {info[2]}\n"
        response += f"**Current Weight:** {weight:.1%} of portfolio\n\n"

        # Positioning context
        if weight > 0.35:
            response += f"⚡ **{ticker} is your LARGEST position.** "
            response += "This concentration indicates strong conviction in this asset.\n\n"
        elif weight > 0.25:
            response += f"📌 **{ticker} is a significant holding.** "
            response += "Well-balanced relative to the overall portfolio.\n\n"
        elif weight > 0:
            response += f"📎 **{ticker} is a smaller allocation.** "
            response += "The system may be underweighting this due to risk signals.\n\n"

        # Regime-based commentary
        regime = self.portfolio_context.get("regime", 1)
        regime_val = int(regime) if isinstance(regime, (int, float)) else 1

        if ticker == "SPY":
            if regime_val == 2:
                response += "⚠️ In the current **bearish regime**, SPY carries elevated risk. "
                response += "The system has likely reduced equity exposure.\n"
            elif regime_val == 0:
                response += "✅ In the current **bullish regime**, SPY is well-positioned for growth.\n"
            else:
                response += "🔄 In the **transitional regime**, SPY allocation is monitored closely.\n"
        elif ticker == "GLD":
            if regime_val == 2:
                response += "🛡️ Gold typically performs well in **bearish/volatile regimes** as a safe haven. "
                response += "Higher allocation makes sense.\n"
            else:
                response += "📉 In calmer markets, gold may underperform equities but provides diversification.\n"
        elif ticker == "AGG":
            response += "🏦 Bonds provide stability and reduce overall portfolio volatility. "
            if regime_val == 2:
                response += "Higher bond allocation is defensive positioning.\n"
            else:
                response += "Current allocation provides a good risk/return balance.\n"

        # Sentiment if available
        sent_data = sentiment.get("data", None)
        if sent_data is not None and hasattr(sent_data, 'iterrows'):
            ticker_sent = sent_data[sent_data["ticker"] == ticker]
            if not ticker_sent.empty:
                compound = ticker_sent["compound"].values[0]
                signal = ticker_sent["signal"].values[0]
                response += f"\n📰 **News Sentiment:** {compound:+.3f} ({signal})\n"

        return response

    def _response_performance(self):
        metrics = self.portfolio_context.get("metrics", {})
        cagr = metrics.get("CAGR", 0)
        sharpe = metrics.get("Sharpe", 0)
        max_dd = metrics.get("Max Drawdown", 0)
        vol = metrics.get("Volatility", 0)
        sortino = metrics.get("Sortino", 0)
        calmar = metrics.get("Calmar", 0)

        response = "## 📊 Portfolio Performance Summary\n\n"

        # Overall assessment
        if sharpe > 1.0:
            response += "🟢 **Overall: STRONG performance!**\n\n"
        elif sharpe > 0.5:
            response += "🟡 **Overall: GOOD performance.**\n\n"
        elif sharpe > 0:
            response += "🟠 **Overall: MODERATE performance.**\n\n"
        else:
            response += "🔴 **Overall: POOR performance. Action needed.**\n\n"

        response += f"| Metric | Value | Assessment |\n"
        response += f"|--------|-------|------------|\n"
        response += f"| CAGR | {cagr:.2%} | {'✅ Positive' if cagr > 0 else '❌ Negative'} |\n"
        response += f"| Sharpe | {sharpe:.2f} | {'✅ Good' if sharpe > 1 else '🟡 OK' if sharpe > 0.5 else '❌ Poor'} |\n"
        response += f"| Sortino | {sortino:.2f} | {'✅ Good' if sortino > 1 else '🟡 OK' if sortino > 0.5 else '❌ Poor'} |\n"
        response += f"| Volatility | {vol:.2%} | {'✅ Low' if vol < 0.10 else '🟡 Moderate' if vol < 0.15 else '❌ High'} |\n"
        response += f"| Max Drawdown | {max_dd:.2%} | {'✅ Contained' if abs(max_dd) < 0.15 else '🟡 Moderate' if abs(max_dd) < 0.25 else '❌ Severe'} |\n"
        response += f"| Calmar | {calmar:.2f} | {'✅ Good' if calmar > 0.5 else '🟡 OK' if calmar > 0 else '❌ Poor'} |\n\n"

        if cagr > 0:
            response += f"💰 Your portfolio is **growing at {cagr:.1%} per year** "
            response += f"with a risk-adjusted return (Sharpe) of **{sharpe:.2f}**. "
            if sharpe > 1:
                response += "This is considered excellent risk-adjusted performance!"
            else:
                response += "There's room for optimization."
        else:
            response += f"⚠️ Your portfolio is currently **losing {abs(cagr):.1%} per year**. "
            response += "Consider reviewing your strategy parameters."

        return response

    def _response_risk(self):
        metrics = self.portfolio_context.get("metrics", {})
        max_dd = metrics.get("Max Drawdown", 0)
        vol = metrics.get("Volatility", 0)
        cvar = metrics.get("CVaR", 0)

        response = "## 🛡️ Risk Analysis\n\n"

        # Risk level
        if abs(max_dd) < 0.15 and vol < 0.10:
            response += "🟢 **Risk Level: LOW** — Your portfolio is well-protected.\n\n"
        elif abs(max_dd) < 0.25 and vol < 0.15:
            response += "🟡 **Risk Level: MODERATE** — Within acceptable limits.\n\n"
        else:
            response += "🔴 **Risk Level: HIGH** — Consider tightening risk controls.\n\n"

        response += f"📉 **Max Drawdown:** {max_dd:.2%}\n"
        response += f"   The worst peak-to-trough decline was {abs(max_dd):.1%}. "
        if abs(max_dd) < 0.15:
            response += "This is well within the 15% limit. ✅\n\n"
        elif abs(max_dd) < 0.25:
            response += "This is moderate — the system reduced exposure during the decline.\n\n"
        else:
            response += "⚠️ This is significant. Consider reviewing drawdown limits.\n\n"

        response += f"📊 **Volatility:** {vol:.2%} annualized\n"
        response += f"   Your portfolio's daily fluctuations translate to ~{vol:.1%} annual variation.\n\n"

        response += f"⚠️ **CVaR (95%):** {cvar:.4f}\n"
        response += f"   On the worst 5% of days, average loss is {abs(cvar):.2%}.\n\n"

        response += "**Risk Controls Active:**\n"
        response += "  ✅ Graduated drawdown protection (25-100% exposure)\n"
        response += "  ✅ Volatility targeting\n"
        response += "  ✅ Position limits (max 60% per asset)\n"
        response += "  ✅ Long-only constraint (no shorting)\n"

        return response

    def _response_allocation(self):
        weights = self.portfolio_context.get("current_weights", [])
        tickers = self.portfolio_context.get("tickers", [])

        response = "## 📈 Current Portfolio Allocation\n\n"

        for i, ticker in enumerate(tickers):
            w = float(weights[i]) if i < len(weights) else 0
            bar = "█" * int(w * 30) + "░" * (30 - int(w * 30))
            response += f"**{ticker}** {bar} **{w:.1%}**\n"

        response += "\n"

        # Analysis
        if len(weights) > 0:
            max_w = max(float(w) for w in weights)
            min_w = min(float(w) for w in weights)
            if max_w - min_w < 0.10:
                response += "📊 The allocation is **well-balanced** across assets.\n"
            else:
                max_idx = [float(w) for w in weights].index(max_w)
                response += f"📌 The portfolio is **tilted toward {tickers[max_idx]}** ({max_w:.1%}). "
                regime = self.portfolio_context.get("regime", 1)
                if int(regime) == 2:
                    response += "This may reflect defensive positioning in the bearish regime.\n"
                else:
                    response += "This reflects the optimizer's view of best risk-adjusted returns.\n"

        return response

    def _response_regime(self):
        regime = self.portfolio_context.get("regime", 1)
        regime_val = int(regime) if isinstance(regime, (int, float)) else 1

        response = "## 🌡️ Market Regime Analysis\n\n"

        if regime_val == 0:
            response += "🟢 **Current Regime: LOW VOLATILITY (Bullish)**\n\n"
            response += "The market is calm with low volatility and positive momentum.\n"
            response += "This is typically favorable for equities.\n\n"
            response += "**Implications:**\n"
            response += "  • Higher equity allocation is appropriate\n"
            response += "  • Risk controls can be less restrictive\n"
            response += "  • Momentum strategies tend to work well\n"
        elif regime_val == 2:
            response += "🔴 **Current Regime: HIGH VOLATILITY (Bearish)**\n\n"
            response += "The market is experiencing elevated volatility and negative trends.\n"
            response += "This regime calls for defensive positioning.\n\n"
            response += "**Implications:**\n"
            response += "  • Reduce equity exposure\n"
            response += "  • Increase allocation to bonds and gold\n"
            response += "  • Tighten drawdown protection\n"
            response += "  • Monitor for regime transition signals\n"
        else:
            response += "🟡 **Current Regime: TRANSITIONAL (Neutral)**\n\n"
            response += "The market is between clear bullish/bearish states.\n"
            response += "This is a period of uncertainty.\n\n"
            response += "**Implications:**\n"
            response += "  • Maintain balanced allocation\n"
            response += "  • Watch for regime change signals\n"
            response += "  • Moderate risk exposure\n"

        response += "\n*Regime is detected using Hidden Markov Models (HMM) on market features.*"

        return response

    def _response_explain_metrics(self, msg):
        response = "## 📖 Metric Explanation\n\n"

        if "sharpe" in msg:
            response += "### Sharpe Ratio\n"
            response += "**What:** Return earned per unit of risk taken.\n\n"
            response += "**Formula:** `(Return - Risk-Free Rate) / Volatility`\n\n"
            response += "**Interpretation:**\n"
            response += "  • < 0: Losing money — bad\n"
            response += "  • 0 - 0.5: Below average\n"
            response += "  • 0.5 - 1.0: Acceptable\n"
            response += "  • **> 1.0: Good** ✅\n"
            response += "  • > 1.5: Very good\n"
            response += "  • > 2.0: Excellent\n\n"
            sharpe = self.portfolio_context.get("metrics", {}).get("Sharpe", 0)
            response += f"**Your Sharpe: {sharpe:.2f}** — "
            if sharpe > 1:
                response += "Excellent! Your returns justify the risk taken. 🎯"
            elif sharpe > 0.5:
                response += "Good, but there may be room for improvement."
            else:
                response += "Below average. Consider strategy optimization."

        elif "sortino" in msg:
            response += "### Sortino Ratio\n"
            response += "**What:** Like Sharpe, but only penalizes *downside* volatility.\n\n"
            response += "**Why it matters:** Not all volatility is bad — upside volatility is good!\n"
            response += "Sortino only counts negative returns as risk.\n\n"
            sortino = self.portfolio_context.get("metrics", {}).get("Sortino", 0)
            response += f"**Your Sortino: {sortino:.2f}** — "
            if sortino > 1:
                response += "Strong downside protection! ✅"
            else:
                response += "Room to improve downside management."

        elif "calmar" in msg:
            response += "### Calmar Ratio\n"
            response += "**What:** Annual return divided by maximum drawdown.\n\n"
            response += "**Formula:** `CAGR / |Max Drawdown|`\n\n"
            response += "Measures how well returns compensate for the worst crash.\n"
            response += "Higher is better. > 0.5 is good, > 1.0 is excellent.\n"

        elif "cagr" in msg:
            response += "### CAGR (Compound Annual Growth Rate)\n"
            response += "**What:** The average yearly growth rate of your portfolio.\n\n"
            response += "**Example:** CAGR of 7.7% means if you invested $10,000,\n"
            response += "after 1 year you'd have ~$10,770.\n\n"
            cagr = self.portfolio_context.get("metrics", {}).get("CAGR", 0)
            response += f"**Your CAGR: {cagr:.2%}**\n"

        elif "drawdown" in msg or "max dd" in msg:
            response += "### Maximum Drawdown\n"
            response += "**What:** The largest peak-to-trough decline in portfolio value.\n\n"
            response += "**Example:** If portfolio went from $10,000 to $8,000, that's -20% drawdown.\n\n"
            response += "**Why it matters:** Shows the worst-case scenario you've experienced.\n"
            max_dd = self.portfolio_context.get("metrics", {}).get("Max Drawdown", 0)
            response += f"\n**Your Max DD: {max_dd:.2%}**"

        else:
            response += "Here are the key portfolio metrics:\n\n"
            for key, value in self.portfolio_context.get("metrics", {}).items():
                if isinstance(value, float):
                    response += f"  • **{key}:** {value:.4f}\n"
            response += "\nAsk me about any specific metric for a detailed explanation!"

        return response

    def _response_sentiment(self):
        sentiment = self.portfolio_context.get("sentiment", {})
        response = "## 📰 Market Sentiment Analysis\n\n"

        overall = sentiment.get("overall_score", 0)
        signal = sentiment.get("market_signal", "NEUTRAL")

        if signal == "RISK-ON":
            response += "🟢 **Market Sentiment: POSITIVE (Risk-On)**\n\n"
            response += "Financial news is predominantly bullish. Market participants are optimistic.\n"
        elif signal == "RISK-OFF":
            response += "🔴 **Market Sentiment: NEGATIVE (Risk-Off)**\n\n"
            response += "Financial news shows bearish signals. Caution is warranted.\n"
        else:
            response += "🟡 **Market Sentiment: NEUTRAL**\n\n"
            response += "Mixed sentiment in financial news. No strong directional bias.\n"

        response += f"\n**Overall Sentiment Score:** {overall:+.3f} (range: -1 to +1)\n\n"

        # Per-ticker sentiment
        sent_data = sentiment.get("data", None)
        if sent_data is not None and hasattr(sent_data, 'iterrows'):
            response += "**Per-Ticker Breakdown:**\n\n"
            for _, row in sent_data.iterrows():
                emoji = "🟢" if row["compound"] > 0.05 else "🔴" if row["compound"] < -0.05 else "🟡"
                response += f"  {emoji} **{row['ticker']}:** {row['compound']:+.3f} ({row['signal']}) — {row['n_articles']} articles\n"

        response += "\n*Sentiment is analyzed using FinBERT or keyword-based NLP on financial headlines.*"

        return response

    def _response_stress(self):
        stress = self.portfolio_context.get("stress_results", {})
        response = "## ⚡ Stress Test Results\n\n"

        if not stress:
            response += "No stress tests have been run yet. "
            response += "Click '🏃 Run Stress Tests' in the dashboard to simulate crisis scenarios.\n"
            return response

        passed = sum(1 for r in stress.values() if r.get("passed", False))
        total = len(stress)

        response += f"**Overall: {passed}/{total} scenarios passed**\n\n"

        for name, result in stress.items():
            status = "✅" if result.get("passed", False) else "❌"
            response += f"  {status} **{result['scenario']}:** Max DD = {result['max_drawdown']:.2%}, "
            response += f"Final Value = {result['final_portfolio_value']:.4f}\n"

        response += "\n"
        if passed == total:
            response += "🎯 **The portfolio survives all crisis scenarios!** Risk management is robust."
        elif passed > total / 2:
            response += "🟡 **Partial resilience.** Some scenarios still cause significant losses."
        else:
            response += "🔴 **Weak stress test performance.** Risk management needs improvement."

        return response

    def _response_recommendation(self):
        metrics = self.portfolio_context.get("metrics", {})
        regime = self.portfolio_context.get("regime", 1)
        regime_val = int(regime) if isinstance(regime, (int, float)) else 1
        sharpe = metrics.get("Sharpe", 0)
        max_dd = metrics.get("Max Drawdown", 0)

        response = "## 💡 AI Recommendations\n\n"
        response += "*Based on current portfolio data and market conditions:*\n\n"

        # Performance-based
        if sharpe > 1.0:
            response += "1. ✅ **Maintain current strategy** — Sharpe > 1.0 is strong.\n"
        elif sharpe > 0.5:
            response += "1. 🟡 **Strategy is acceptable** but consider optimization.\n"
        else:
            response += "1. ⚠️ **Review strategy parameters** — risk-adjusted returns are poor.\n"

        # Drawdown-based
        if abs(max_dd) > 0.20:
            response += "2. 🛡️ **Tighten drawdown limits** — current max DD is above comfort zone.\n"
        else:
            response += "2. ✅ **Drawdown well-controlled** at {:.1%}.\n".format(abs(max_dd))

        # Regime-based
        if regime_val == 2:
            response += "3. 🔴 **Bearish regime active** — consider:\n"
            response += "   • Increasing bond/gold allocation\n"
            response += "   • Reducing equity exposure\n"
            response += "   • Monitoring for regime transition\n"
        elif regime_val == 0:
            response += "3. 🟢 **Bullish regime** — consider:\n"
            response += "   • Maintaining or increasing equity allocation\n"
            response += "   • Taking advantage of momentum\n"
        else:
            response += "3. 🟡 **Transitional regime** — maintain balanced positioning.\n"

        response += "\n⚠️ *This is AI-generated analysis, not financial advice. "
        response += "Always consult a qualified financial advisor.*"

        return response

    def _response_benchmark(self):
        metrics = self.portfolio_context.get("metrics", {})
        sharpe = metrics.get("Sharpe", 0)
        cagr = metrics.get("CAGR", 0)

        response = "## 📊 Benchmark Comparison\n\n"
        response += "Your Adaptive Strategy vs common benchmarks:\n\n"
        response += "| Strategy | Your Sharpe vs Theirs |\n"
        response += "|----------|---------------------|\n"

        benchmarks = [
            ("Equal Weight (1/N)", 0.71),
            ("60/40 Portfolio", 0.62),
            ("Buy & Hold", -0.11),
            ("Inverse Volatility", 0.55),
            ("Minimum Variance", 0.13),
        ]

        for name, bm_sharpe in benchmarks:
            if sharpe > bm_sharpe:
                response += f"| {name} | ✅ You WIN ({sharpe:.2f} > {bm_sharpe:.2f}) |\n"
            else:
                response += f"| {name} | ❌ You LOSE ({sharpe:.2f} < {bm_sharpe:.2f}) |\n"

        wins = sum(1 for _, bm in benchmarks if sharpe > bm)
        response += f"\n**Score: {wins}/{len(benchmarks)} benchmarks beaten on Sharpe ratio.**"

        return response

    def _response_default(self, msg):
        return (
            "🤔 I'm not sure I understood that specifically. Let me help you!\n\n"
            "Here are some things you can ask me:\n\n"
            f"  • \"How is my portfolio performing?\"\n"
            f"  • \"Tell me about SPY\" (or any ticker)\n"
            f"  • \"What are the risks?\"\n"
            f"  • \"What is the current market regime?\"\n"
            f"  • \"Explain Sharpe ratio\"\n"
            f"  • \"What do you recommend?\"\n"
            f"  • \"What's the market sentiment?\"\n"
            f"  • \"How did stress tests go?\"\n"
            f"  • \"Compare me to benchmarks\"\n"
        )

    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
