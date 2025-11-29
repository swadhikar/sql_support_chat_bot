"""
Customer Support Bot with Evaluation Pipeline
A complete GenAI application with performance measurement and optimization
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Optional
import sqlite3
from pathlib import Path

# You'll need: pip install openai python-dotenv
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class SupportBot:
    """Main chatbot with logging and metrics"""
    
    def __init__(self, db_path: str = "support_bot.db", model: str = "gpt-3.5-turbo"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.db_path = db_path
        self._init_database()
        
        # Knowledge base (in real app, this would be vector DB)
        self.knowledge_base = """
        Company: TechShop
        Products: Laptops, Phones, Tablets
        
        Return Policy: 30-day return window, must have receipt
        Shipping: Free shipping on orders over $50, 3-5 business days
        Warranty: 1-year manufacturer warranty on all electronics
        Customer Service Hours: Mon-Fri 9am-6pm EST
        Contact: support@techshop.com, 1-800-TECH-SHOP
        """
    
    def _init_database(self):
        """Initialize SQLite database for logging"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                question TEXT,
                answer TEXT,
                model TEXT,
                prompt_version TEXT,
                latency_ms REAL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                cost_usd REAL,
                user_feedback INTEGER
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER,
                metric_name TEXT,
                metric_value REAL,
                evaluator TEXT,
                timestamp TEXT,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        
        conn.commit()
        conn.close()
    
    def get_prompt(self, version: str = "v1") -> str:
        """Different prompt versions for A/B testing"""
        prompts = {
            "v1": """You are a helpful customer support agent for TechShop.
Use the following knowledge to answer customer questions.
Be concise and friendly.

Knowledge:
{knowledge}

Question: {question}
Answer:""",
            
            "v2": """You are a professional customer support representative for TechShop.
Answer based ONLY on the provided knowledge. If you don't know, say so.
Always be polite and offer to escalate if needed.

Knowledge Base:
{knowledge}

Customer Question: {question}
Your Response:""",
            
            "v3": """You are TechShop's AI support assistant.
Guidelines:
1. Answer only from the knowledge base below
2. Be warm and empathetic
3. Keep responses under 100 words
4. End with "Is there anything else I can help with?"

Knowledge:
{knowledge}

Question: {question}
Answer:"""
        }
        return prompts.get(version, prompts["v1"])
    
    def answer_question(
        self, 
        question: str, 
        prompt_version: str = "v1"
    ) -> Dict:
        """Answer a question and log metrics"""
        start_time = time.time()
        
        prompt = self.get_prompt(prompt_version).format(
            knowledge=self.knowledge_base,
            question=question
        )
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=200
            )
            
            answer = response.choices[0].message.content
            latency_ms = (time.time() - start_time) * 1000
            
            # Calculate cost (approximate GPT-3.5 pricing)
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            cost_usd = (input_tokens * 0.0005 + output_tokens * 0.0015) / 1000
            
            # Log to database
            conversation_id = self._log_conversation(
                question=question,
                answer=answer,
                prompt_version=prompt_version,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd
            )
            
            return {
                "conversation_id": conversation_id,
                "question": question,
                "answer": answer,
                "latency_ms": latency_ms,
                "tokens": {"input": input_tokens, "output": output_tokens},
                "cost_usd": cost_usd,
                "model": self.model,
                "prompt_version": prompt_version
            }
            
        except Exception as e:
            return {"error": str(e)}
    
    def _log_conversation(
        self, 
        question: str, 
        answer: str, 
        prompt_version: str,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float
    ) -> int:
        """Log conversation to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO conversations 
            (timestamp, question, answer, model, prompt_version, 
             latency_ms, input_tokens, output_tokens, cost_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(),
            question,
            answer,
            self.model,
            prompt_version,
            latency_ms,
            input_tokens,
            output_tokens,
            cost_usd
        ))
        
        conversation_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return conversation_id
    
    def add_feedback(self, conversation_id: int, feedback: int):
        """Add user feedback (1 for thumbs up, -1 for thumbs down)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "UPDATE conversations SET user_feedback = ? WHERE id = ?",
            (feedback, conversation_id)
        )
        
        conn.commit()
        conn.close()
    
    def get_metrics(self, prompt_version: Optional[str] = None) -> Dict:
        """Calculate performance metrics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if prompt_version:
            query = "SELECT * FROM conversations WHERE prompt_version = ?"
            cursor.execute(query, (prompt_version,))
        else:
            cursor.execute("SELECT * FROM conversations")
        
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            return {"error": "No data available"}
        
        total = len(rows)
        avg_latency = sum(row[6] for row in rows) / total
        avg_cost = sum(row[9] for row in rows) / total
        avg_tokens = sum(row[7] + row[8] for row in rows) / total
        
        feedback_count = sum(1 for row in rows if row[10] is not None)
        positive_feedback = sum(1 for row in rows if row[10] == 1)
        satisfaction_rate = (positive_feedback / feedback_count * 100) if feedback_count > 0 else 0
        
        return {
            "total_conversations": total,
            "avg_latency_ms": round(avg_latency, 2),
            "avg_cost_usd": round(avg_cost, 6),
            "avg_tokens": round(avg_tokens, 2),
            "feedback_received": feedback_count,
            "satisfaction_rate": round(satisfaction_rate, 2),
            "prompt_version": prompt_version or "all"
        }


if __name__ == "__main__":
    # Example usage
    bot = SupportBot()
    
    # Test questions
    questions = [
        "What's your return policy?",
        "How long does shipping take?",
        "What are your customer service hours?",
        "Do you offer warranty on laptops?"
    ]
    
    print("=== Testing Support Bot ===\n")
    
    for q in questions:
        print(f"Q: {q}")
        result = bot.answer_question(q, prompt_version="v1")
        print(f"A: {result['answer']}")
        print(f"Latency: {result['latency_ms']:.2f}ms | Cost: ${result['cost_usd']:.6f}")
        print("-" * 80)
        print()
    
    # Show metrics
    print("\n=== Performance Metrics ===")
    metrics = bot.get_metrics()
    for key, value in metrics.items():
        print(f"{key}: {value}")