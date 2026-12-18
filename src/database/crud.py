
from sqlalchemy.orm import Session

from src.database.models import Conversation, ChatMessage


def create_conversation(db: Session, session_id: str):
    conversation = db.query(Conversation).filter(
        Conversation.session_id == session_id
    ).first()

    if conversation:
        return conversation

    conversation = Conversation(session_id=session_id)

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return conversation


def save_message(
    db: Session,
    session_id: str,
    role: str,
    content: str
):
    conversation = create_conversation(db, session_id)

    message = ChatMessage(
        conversation_id=conversation.id,
        role=role,
        content=content
    )

    db.add(message)
    db.commit()
    db.refresh(message)

    return message


def get_conversation_messages(db: Session, session_id: str):
    conversation = db.query(Conversation).filter(
        Conversation.session_id == session_id
    ).first()

    if not conversation:
        return []

    messages = db.query(ChatMessage).filter(
        ChatMessage.conversation_id == conversation.id
    ).order_by(ChatMessage.created_at).all()

    return [
        {
            "role": message.role,
            "content": message.content,
            "created_at": message.created_at.isoformat()
        }
        for message in messages
    ]
