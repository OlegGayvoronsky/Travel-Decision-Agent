from datetime import date
from decimal import Decimal

from pydantic import AwareDatetime, BaseModel, Field, HttpUrl


class Request(BaseModel):
    request_id: str
    text: str

class TravelRequest(BaseModel):
    origin: str
    destination: str
    travelers: int = Field(ge=1)
    duration_days: int = Field(ge=1)
    budget_rub: Decimal = Field(ge=0)
    max_travel_minutes: int = Field(ge=0)
    preferences: list[str] = []
    departure_date: date
    return_date: date
    transport_types: list[str]

class TransportOffer(BaseModel):
    provider: str
    offer_id: str
    transport_type: str
    origin: str
    destination: str
    departure_at: AwareDatetime
    arrival_at: AwareDatetime
    duration_minutes: int = Field(ge=0)
    travelers: int = Field(ge=1)
    total_price: Decimal = Field(ge=0)
    currency: str
    retrieved_at: AwareDatetime
    source_url: HttpUrl


class HotelOffer(BaseModel):
    provider: str
    offer_id: str
    hotel_name: str
    check_in: date
    check_out: date
    guest_count: int = Field(ge=1)
    nights: int = Field(ge=1)
    total_price: Decimal = Field(ge=0)
    currency: str
    retrieved_at: AwareDatetime
    source_url: HttpUrl

class TravelDestination(BaseModel):
    destination_id: str
    name: str
    region: str
    country: str
    description: str
    tags: list[str]
    highlights: list[str]
    recommended_days: int = Field(ge=1)
    seasonality: str
    source_url: HttpUrl
    last_reviewed_at: AwareDatetime

class TripCandidates(BaseModel):
    transport_forth: list[TransportOffer]
    transport_back: list[TransportOffer]
    hotel: HotelOffer
    destination: TravelDestination
    