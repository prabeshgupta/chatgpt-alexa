import openai
import logging
from ask_sdk_core.skill_builder import SkillBuilder
from ask_sdk_core.dispatch_components import AbstractRequestHandler, AbstractExceptionHandler
from ask_sdk_core.handler_input import HandlerInput
from ask_sdk_model import Response
from ask_sdk_core.utils import is_request_type, is_intent_name

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# OpenAI API key
openai.api_key = "sk-api"  # Replace with your actual key

def get_openai_response(messages: list) -> str:
    """
    Calls the OpenAI API using ChatCompletion with the full message history.
    """
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",  # Change model if needed (e.g., "gpt-3.5-turbo")
            messages=messages,
            max_tokens=1500,
            temperature=0.7
        )
        text = response.choices[0].message.content.strip()
        text = " ".join(text.split())
        if not text:
            text = "Sorry, I don't have an answer for that."
        return text
    except Exception as e:
        logger.error(f"Error communicating with OpenAI: {e}", exc_info=True)
        return "Sorry, I can't get a response right now."

class LaunchRequestHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return is_request_type("LaunchRequest")(handler_input)

    def handle(self, handler_input):
        # Initialize an empty message history if it doesn’t exist
        session_attributes = handler_input.attributes_manager.session_attributes
        if "messages" not in session_attributes:
            session_attributes["messages"] = []

        speech_text = "What would you like to know?"
        return (
            handler_input.response_builder
                .speak(speech_text)
                .ask("What would you like to know?")
                .response
        )

class OpenAIIntentHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return is_intent_name("OpenAIIntent")(handler_input)

    def handle(self, handler_input):
        try:
            slots = handler_input.request_envelope.request.intent.slots
            user_question = slots["question"].value if ("question" in slots and slots["question"].value) else None

            if not user_question:
                logger.info("Slot 'question' not detected.")
                # Keep session open with .ask()
                return (
                    handler_input.response_builder
                        .speak("I didn't catch your question. Could you repeat it?")
                        .ask("Can you repeat your question?")
                        .response
                )

            logger.info(f"User asked: {user_question}")

            # Load or initialize session history
            session_attributes = handler_input.attributes_manager.session_attributes
            if "messages" not in session_attributes:
                session_attributes["messages"] = []

            # Add user message to history
            session_attributes["messages"].append({"role": "user", "content": user_question})

            # Get OpenAI response with full history
            openai_response = get_openai_response(session_attributes["messages"])

            # Add assistant message to history
            session_attributes["messages"].append({"role": "assistant", "content": openai_response})

            # Keep session open for follow-up questions
            return (
                handler_input.response_builder
                    .speak(openai_response)
                    .ask("Do you have another question?")
                    .response
            )
        except Exception as e:
            logger.error(f"Error in OpenAIIntentHandler: {e}", exc_info=True)
            # Generic error, keeping session open
            return (
                handler_input.response_builder
                    .speak("There was a problem processing your request. Please try again.")
                    .ask("What would you like to ask?")
                    .response
            )

class HelpIntentHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return is_intent_name("AMAZON.HelpIntent")(handler_input)

    def handle(self, handler_input):
        speech_text = ("I can help you by answering questions about many topics. "
                       "Simply say something like: 'What do you know about X?' or 'Tell me about X.'")
        # Keep session open with .ask()
        return (
            handler_input.response_builder
                .speak(speech_text)
                .ask("How else can I help you?")
                .response
        )

class FallbackIntentHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return is_intent_name("AMAZON.FallbackIntent")(handler_input)

    def handle(self, handler_input):
        speech_text = ("Sorry, I'm not sure what you mean. "
                       "Try asking me something different.")
        # Keep session open with .ask()
        return (
            handler_input.response_builder
                .speak(speech_text)
                .ask("How else can I help you?")
                .response
        )

class CancelOrStopIntentHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return (
            is_intent_name("AMAZON.CancelIntent")(handler_input) or
            is_intent_name("AMAZON.StopIntent")(handler_input)
        )

    def handle(self, handler_input):
        # Close session with .speak() only
        return handler_input.response_builder.speak("Goodbye").response

class SessionEndedRequestHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return is_request_type("SessionEndedRequest")(handler_input)

    def handle(self, handler_input):
        # Nothing to do here
        return handler_input.response_builder.response

class CatchAllExceptionHandler(AbstractExceptionHandler):
    def can_handle(self, handler_input, exception):
        return True

    def handle(self, handler_input, exception):
        logger.error(exception, exc_info=True)
        # Generic error handler, keep session open
        return (
            handler_input.response_builder
                .speak("Sorry, an internal error occurred.")
                .ask("Can you try again?")
                .response
        )

sb = SkillBuilder()
sb.add_request_handler(LaunchRequestHandler())
sb.add_request_handler(OpenAIIntentHandler())
sb.add_request_handler(HelpIntentHandler())
sb.add_request_handler(FallbackIntentHandler())
sb.add_request_handler(CancelOrStopIntentHandler())
sb.add_request_handler(SessionEndedRequestHandler())
sb.add_exception_handler(CatchAllExceptionHandler())

lambda_handler = sb.lambda_handler()
