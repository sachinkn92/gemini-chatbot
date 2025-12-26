import os
from dotenv import load_dotenv
import requests
import json

# Load environment variables from .env file
load_dotenv()

# Configure the API
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

# Correct API endpoint for streaming
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:streamGenerateContent"

class GeminiChatbot:
    def __init__(self):
        """Initialize the chatbot with conversation history"""
        self.history = []
    
    def chat_stream(self, user_message):
        """Send a message and get a streaming response"""
        try:
            # Build the message history for context
            contents = []
            
            # Add previous messages
            for msg in self.history:
                contents.append({
                    "role": "user",
                    "parts": [{"text": msg['user']}]
                })
                contents.append({
                    "role": "model",
                    "parts": [{"text": msg['assistant']}]
                })
            
            # Add current user message
            contents.append({
                "role": "user",
                "parts": [{"text": user_message}]
            })
            
            # Prepare request
            payload = {
                "contents": contents,
                "generationConfig": {
                    "temperature": 0.7,
                    "topK": 40,
                    "topP": 0.95,
                    "maxOutputTokens": 1024,
                }
            }
            
            headers = {
                "Content-Type": "application/json"
            }
            
            # Stream the response
            print("Assistant: ", end="", flush=True)
            full_response = ""
            
            with requests.post(
                f"{API_URL}?key={api_key}",
                headers=headers,
                json=payload,
                stream=True,
                timeout=30
            ) as response:
                if response.status_code != 200:
                    try:
                        error_data = response.json()
                        # Handle both list and dict responses
                        if isinstance(error_data, list):
                            error_msg = error_data[0].get('error', {}).get('message', 'Unknown error')
                        else:
                            error_msg = error_data.get('error', {}).get('message', 'Unknown error')
                    except:
                        error_msg = f"HTTP {response.status_code}: {response.text}"
                    
                    print(f"❌ Error: {error_msg}")
                    return None
                
                # Process streaming chunks
                for line in response.iter_lines():
                    if line:
                        try:
                            chunk = json.loads(line)
                            if "candidates" in chunk and chunk["candidates"]:
                                candidate = chunk["candidates"][0]
                                if "content" in candidate and "parts" in candidate["content"]:
                                    for part in candidate["content"]["parts"]:
                                        if "text" in part:
                                            text = part["text"]
                                            print(text, end="", flush=True)
                                            full_response += text
                        except json.JSONDecodeError:
                            continue
            
            print("\n")  # New line after response
            
            # Save to history
            if full_response:
                self.history.append({
                    "user": user_message,
                    "assistant": full_response
                })
            
            return full_response
        
        except Exception as e:
            error_msg = str(e)
            print(f"❌ Error: {error_msg}")
            
            # Help with common errors
            if "429" in error_msg or "quota" in error_msg.lower():
                print("\n💡 Rate limit hit! Wait ~1 minute and try again.")
            elif "timeout" in error_msg.lower():
                print("\n💡 Request timed out. Try again.")
            
            return None
    
    def show_history(self):
        """Display conversation history"""
        if not self.history:
            print("📝 No conversation history yet.\n")
            return
        
        print("\n" + "="*50)
        print("📚 CONVERSATION HISTORY")
        print("="*50)
        
        for i, msg in enumerate(self.history, 1):
            print(f"\n[Message {i}]")
            print(f"You: {msg['user']}")
            # Truncate long responses
            bot_text = msg['assistant'][:200] + "..." if len(msg['assistant']) > 200 else msg['assistant']
            print(f"Bot: {bot_text}")
        
        print("\n" + "="*50 + "\n")
    
    def save_history(self, filename="chat_history.txt"):
        """Save conversation to a file"""
        with open(filename, "w", encoding="utf-8") as f:
            for i, msg in enumerate(self.history, 1):
                f.write(f"[Message {i}]\n")
                f.write(f"You: {msg['user']}\n")
                f.write(f"Bot: {msg['assistant']}\n")
                f.write("-"*50 + "\n")
        
        print(f"✅ Chat history saved to {filename}")

def main():
    """Main chatbot interface"""
    print("🤖 Welcome to Gemini Chatbot!")
    print("="*50)
    print("Commands:")
    print("  'history' - View all messages")
    print("  'save' - Save chat to file")
    print("  'quit' - Exit")
    print("="*50 + "\n")
    
    chatbot = GeminiChatbot()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                print("Please enter a message.\n")
                continue
            
            if user_input.lower() == "quit":
                print("👋 Goodbye!")
                break
            
            if user_input.lower() == "history":
                chatbot.show_history()
                continue
            
            if user_input.lower() == "save":
                chatbot.save_history()
                continue
            
            # Get response from Gemini
            chatbot.chat_stream(user_message=user_input)
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")

if __name__ == "__main__":
    main()
