from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, RunContext
from livekit.agents.llm import function_tool
from livekit.plugins import openai, silero, deepgram, sarvam
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Define the agent
class Assistant(Agent):
    """Basic voice assistant with meeting setup capabilities."""

    def __init__(self):
        super().__init__(
            instructions="""You are a helpful and friendly iHelpBD voice assistant.
            You can help users to provide information about iHelpBD (call center solution company) services. Keep your responses concise and natural, as if having a conversation."""
        )

                
    # Add tools to the agent

    @function_tool
    async def get_current_date_and_time(self, context: RunContext) -> str:
        """Get the current date and time."""
        current_datetime = datetime.now().strftime("%B %d, %Y at %I:%M %p")
        return f"The current date and time is {current_datetime}"


    # a tool which has the all information about the company
    @function_tool
    async def get_company_info(self, context: RunContext) -> str:
        """Get the information about the company (iHelpBD)."""
        return "iHelpBD is a call center solution company. We provide call center services to our clients. We have a team of experienced and dedicated professionals who are committed to providing the best possible service to our clients. We are located in Dhaka, Bangladesh. Our website is www.ihelpbd.com. Our email is info@ihelpbd.com. Our phone number is +8801672063705. Address: 2nd Floor, House # 1, Road # 14, Dhanmondi-27, Dhaka, Bangladesh."

    # a tool which has the all services/products/solutions of the company
    @function_tool
    async def get_company_services(self, context: RunContext) -> str:
        """Get the details about the company's services/products/solutions (iHelpBD)."""
        return """ iHelpBD provides the following services:
         1. Call Center Software Solutions:
        icontact call center solution is built directly into their multi-channel help desk, Experience on the fly integrations with Agent toolbars & pre-built connectors for leading third-party CRM .
        2. IP-PBX Solutions:
IP PBX systems Unified Communications System or business phone system, handle internal traffic between stations and act as the gatekeeper to the outside world.
        3. Advanced IVR Solutions:
Advanced Interactive Voice Response (IVR) is a web-based system used for building complex call handling and messaging solutions.
        4. CRM Based Call Center Software:
Call center CRM software lets contact center agents access information quickly - and in real-time - to supply customers with relevant information during telephone and other support channels. With this knowledge on-hand, agents - and customers - can save time that would otherwise be spent collecting the same information a customer had already provided previously.
Basic features:
unlimited records, Email, sms integrations ,call center, Free custom fields, Free quotes & invoices, integrations (RestAPI)

        5. Omnichannel Communications Call Center:
Customers want the ability to contact companies via their methods of choice. Your call center needs to connect with customers through their preferred channels, integrating all Voice, SMS, Email, Chat, Social, and other touchpoints and channels into one platform.

        6. AI Chatbot:
        AI chatbot is a virtual assistant that uses artificial intelligence to interact with customers and provide them with information and support.
           """
    
    # a tool which has the all clients of the company
    @function_tool
    async def get_company_clients(self, context: RunContext) -> str:
        """Get the list of clients of the company (iHelpBD)."""
        return "Clients include BAT, UNHCR, ShopUp, Arogga, Praava Health, IFIC Bank, Labaid, and many more."

async def entrypoint(ctx: agents.JobContext):
    """Entry point for the agent."""

    # 🔊 REAL microphone + speakers
    # audio = AutoAudio()
    # Configure the voice pipeline with the essentials
    session = AgentSession(

        # allow_interruptions=False,
        stt=sarvam.STT(
            language="bn-IN",
            model="saarika:v2.5",            
   ),

   
            llm=openai.LLM(
            model="gpt-4.1-mini",            
    ),

    # open ai tts

    #         tts=openai.TTS(
    #             model="gpt-4o-mini-tts",
    #             voice="echo",                
    # ),

            # open ai tts
            tts=openai.TTS(
            voice="echo",            
        ),

            # sarvam tts
    #         tts=sarvam.TTS(
    #             target_language_code="bn-IN",
    #             speaker="manisha",                
    # ),
            vad=silero.VAD.load(),
    )


    # Start the session
    await session.start(
        room=ctx.room,
        agent=Assistant(),
        # Enables the microphone
        
    )

    # Generate initial greeting
    await session.generate_reply(
        instructions="Greet the user in Bangla: "
                     "iHelpBD তে কল করার জন্য আপনাকে ধন্যবাদ। "
                     "১৩ বছর পূর্তিতে আপনাকে শুভেচ্ছা এবং অভিনন্দন। "
                     "আপনাকে কিভাবে সাহায্য করতে পারি?"
    )


if __name__ == "__main__":
    # Run the agent
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))