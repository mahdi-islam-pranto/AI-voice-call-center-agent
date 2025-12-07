import asyncio
from dotenv import load_dotenv
from livekit import agents, rtc
from livekit.agents import Agent, AgentSession, RunContext
from livekit.agents.llm import function_tool
from livekit.plugins import openai, silero, sarvam, google
from datetime import datetime
import os
import logging

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define the agent
class Assistant(Agent):
    """Enhanced voice assistant for proper Q&A sessions."""

    def __init__(self):
        super().__init__(
            instructions="""You are a helpful and friendly iHelpBD voice assistant speaking in Bangla.
            You can help users get information about iHelpBD (call center solution company) services.
            
            Important guidelines:
            - This is a structured question-and-answer session
            - ALWAYS wait for the user to finish their complete question before responding
            - Keep responses concise and clear (2-3 sentences unless more detail is needed)
            - After answering, ask if they need more information or have other questions
            - Use tools to fetch accurate company information
            - Always be polite and professional
            - Speak naturally in Bangla when appropriate
            
            Conversation flow:
            1. User asks a question
            2. You answer completely
            3. You ask if they need anything else
            4. Wait for their response"""
        )

    @function_tool
    async def get_current_date_and_time(self, context: RunContext) -> str:
        """Get the current date and time."""
        current_datetime = datetime.now().strftime("%B %d, %Y at %I:%M %p")
        logger.info(f"Fetching current date and time: {current_datetime}")
        return f"The current date and time is {current_datetime}"

    @function_tool
    async def get_company_info(self, context: RunContext) -> str:
        """Get the information about the company (iHelpBD)."""
        logger.info("Fetching company information")
        return """iHelpBD is a call center solution company in Dhaka, Bangladesh with 13 years of experience.
        Contact: +8801672063705, info@ihelpbd.com
        Website: www.ihelpbd.com
        Address: 2nd Floor, House # 1, Road # 14, Dhanmondi-27, Dhaka, Bangladesh.
        We have a team of experienced professionals committed to providing the best call center services."""

    @function_tool
    async def get_company_services(self, context: RunContext) -> str:
        """Get the details about the company's services/products/solutions (iHelpBD)."""
        logger.info("Fetching company services")
        return """iHelpBD provides the following services:
        
1. Call Center Software Solutions (icontact):
   - Multi-channel help desk integration
   - Agent toolbars & CRM connectors
   
2. IP-PBX Solutions:
   - Unified Communications System
   - Business phone system for internal and external calls
   
3. Advanced IVR Solutions:
   - Web-based Interactive Voice Response
   - Complex call handling and messaging
   
4. CRM Based Call Center Software:
   - Real-time customer information access
   - Unlimited records, Email/SMS integrations
   - Free custom fields, quotes & invoices
   - REST API integrations
   
5. Omnichannel Communications:
   - Voice, SMS, Email, Chat, Social media integration
   - All channels in one unified platform
   
6. AI Chatbot:
   - Virtual assistant with artificial intelligence
   - Automated customer support and information"""
    
    @function_tool
    async def get_company_clients(self, context: RunContext) -> str:
        """Get the list of clients of the company (iHelpBD)."""
        logger.info("Fetching company clients")
        return """Our prestigious clients include:
        BAT, UNHCR, ShopUp, Arogga, Praava Health, IFIC Bank, Labaid, and many more."""

async def entrypoint(ctx: agents.JobContext):
    """Entry point for the agent with proper Q&A configuration."""
    
    logger.info("Starting iHelpBD Voice Assistant")
    
    # Configure the voice pipeline optimized for Q&A sessions
    session = AgentSession(
        # Disable interruptions for proper Q&A flow
        allow_interruptions=False,
        
        # Configure turn detection for clear Q&A
        min_endpointing_delay=1.0,  # Wait 1 second after user stops to ensure they're done
        
        # Speech-to-Text: Sarvam for Bengali with noise reduction
        stt=sarvam.STT(
            language="bn-IN",
            model="saarika:v2.5",
        ),
        
        # LLM: OpenAI GPT-4o-mini for better responses
        llm=openai.LLM(
            model="gpt-4o-mini",
            temperature=0.5,  # More focused and consistent responses
        ),
        

        # Text-to-Speech: OpenAI TTS
        # tts=openai.TTS(
        #     voice="echo",
        #     speed=0.95,  # Slightly slower for clarity
        # ),

        # Text-to-Speech: Sarvam TTS
        # tts=sarvam.TTS(
        #     target_language_code="bn-IN",
        #     # model="bulbul:v2",
        #     speaker="anushka",
        #     # speed=0.95, 
        # ),

        # Text-to-Speech: Gemini TTS
        tts = google.beta.GeminiTTS(
            model="gemini-2.5-flash-preview-tts",
            voice_name="Zephyr",
            instructions="Speak in a friendly and engaging tone.",
            ),
        
        # Voice Activity Detection: Silero VAD with noise suppression
        vad=silero.VAD.load(
            min_speech_duration=0.3,  # ignore very short noises (300ms minimum)
            min_silence_duration=1.0,  # wait 1 second of silence before ending turn
            padding_duration=0.2,     # add padding for cleaner audio capture
            # This helps reduce background noise pickup
        ),
    )

    # Start the session with the room
    await session.start(
        room=ctx.room,
        agent=Assistant(),
    )
    
    logger.info("Session started successfully")
    
    # Wait a brief moment to ensure connection is stable
    logger.info("Waiting for connection to stabilize")
    await asyncio.sleep(1)

    # ALWAYS greet first, regardless of user input
    logger.info("Generating initial greeting")
    await session.generate_reply(
        instructions="""You MUST greet the user first in Bangla. Say exactly:
        "iHelpBD তে কল করার জন্য আপনাকে ধন্যবাদ। 
        ১৩ বছর পূর্তিতে আপনাকে শুভেচ্ছা এবং অভিনন্দন। 
        আপনাকে কিভাবে সাহায্য করতে পারি?"
        
        Speak clearly and wait for the user's question."""
    )
    
    logger.info("Greeting sent, ready for Q&A")


if __name__ == "__main__":
    logger.info("Initializing iHelpBD Voice Assistant CLI")
    
    # Run the agent with optimized worker options
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
        )
    )