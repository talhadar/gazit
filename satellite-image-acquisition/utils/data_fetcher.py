from datetime import datetime
from pystac_client import Client
import logging
import sys
import time

logging.basicConfig(
	level=logging.INFO,
	format="%(asctime)s - %(levelname)s - %(message)s",
	handlers=[logging.StreamHandler(sys.stdout)],
)

MAX_RETRIES = 10
RETRY_BASE_DELAY = 5  # seconds

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

class STACDataFetcher(object):
	def __init__(self, catalog_url, max_retries=MAX_RETRIES, retry_base_delay=RETRY_BASE_DELAY):
		self.catalog_url = catalog_url
		self.MAX_RETRIES = max_retries
		self.RETRY_BASE_DELAY = retry_base_delay

	def construct_filter(self, filter):
		pass

	def construct_filters(self, filters):
		pass

	def find_collection(self, collection_name):
		catalog = Client.open(self.catalog_url)
		collection = [c.id for c in catalog.get_collections() if collection_name in c.id][0]
		return collection

	def get_collection_start_and_end_date_available(self, collection):
		catalog = Client.open(self.catalog_url)
		catalog_collection = catalog.get_collection(collection)
		return catalog_collection.extent.temporal.intervals[0]

	def fetch_data(self, collections, start_date, end_date, limit, filters=None, intersects=None, bbox=None, max_items=None):
		catalog = Client.open(self.catalog_url)

		start_date_str = start_date
		if isinstance(start_date, datetime):
			start_date_str = start_date.strftime("%Y-%m-%d")

		end_date_str = end_date
		if isinstance(end_date, datetime):
			end_date_str = end_date.strftime("%Y-%m-%d")

		formated_datetime_range = "{}/{}".format(start_date_str, end_date_str)

		constructed_filters = self.construct_filters(filters)

		if intersects is not None:
			search = catalog.search(
				collections=collections,
				datetime=formated_datetime_range,
				filter=constructed_filters,
				limit=limit,
				intersects=intersects,
				max_items=max_items
			)
		elif bbox is not None:	
			search = catalog.search(
				collections=collections,
				datetime=formated_datetime_range,
				filter=constructed_filters,
				limit=limit,
				bbox=bbox,
				max_items=max_items
			)					
		else:
			search = catalog.search(
				collections=collections,
				datetime=formated_datetime_range,
				filter=constructed_filters,
				limit=limit,
				max_items=max_items
			)						

		# Retrieve items
		items = search.item_collection()

		return items
	
	def fetch_data_with_retry(self, collections, start_date, end_date, limit, filters=None, intersects=None, bbox=None, max_items=None):
		for attempt in range(1, MAX_RETRIES + 1):
			try:
				return self.fetch_data(collections, start_date, end_date, limit, filters, intersects, bbox, max_items)
			except Exception as e:
				error_str = str(e)
				is_retryable = (
					"QueryCanceledError" in error_str
					or "statement timeout" in error_str
					or "504" in error_str
					or "Gateway Time-out" in error_str
					or "502" in error_str
					or "503" in error_str
					or "429" in error_str 
					or "Rate limit" in error_str
					or isinstance(e, (TimeoutError, ConnectionError))
				)
				if is_retryable:
					if attempt == MAX_RETRIES:
						logging.error(f"all {MAX_RETRIES} retries exhausted. Skipping.")
						raise
					delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
					logging.warning(f"timeout on attempt {attempt}/{MAX_RETRIES}, retrying in {delay}s...")
					time.sleep(delay)
				else:
					raise

class NasaCMRSTACDataFetcher(STACDataFetcher):
	def construct_complex_filter(self, complex_filter):
		if complex_filter["op"] not in ["complex_and", "complex_or"]:
			raise ValueError("op should be complex_or or complex_and")
		
		op = complex_filter["op"][8:]
		complex_args = []

		for filter_value in complex_filter["value"]:
			complex_args.append(self.construct_filter(filter_value))

		return {
			"op": op,
			"args": complex_args
		}
		
		
	def construct_filter(self, filter):
		if filter["op"].startswith("complex"):
			return self.construct_complex_filter(filter)
		
		return 	{
			"op": filter["op"],
			"args": [{"property": filter["property"]}, filter["value"]]
			}
	
	def construct_filters(self, filters):
		if filters is None:
			return {}
		
		constructed_filters = {
			"op": "and",
			"args": []
		}

		for filter in filters:
			constructed_filters["args"].append(self.construct_filter(filter))

		return constructed_filters
	
class STACDataFetcherFactory(object):
	def available_data_fetcher():
		return ["CMR"]
	
	@staticmethod
	def create(catalog_type, catalog_url):
		if catalog_type == "CMR":
			return NasaCMRSTACDataFetcher(catalog_url)

		return STACDataFetcher(catalog_url)