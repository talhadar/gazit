from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import logging, os, time, concurrent.futures
import boto3
import logging
import sys
import os
import time
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError
from botocore.client import Config
from pathlib import Path
from abc import ABC, abstractmethod

class S3ConnectorFactory(object):	
	@staticmethod
	def create(config):
		return Boto3S3Connector(config)

class S3Connector(ABC):
	@abstractmethod
	def read_file(self, bucket_name, s3_path, target_suffix=""):
		pass

	@abstractmethod
	def create_bucket(self, bucket_name):
		pass

	@abstractmethod
	def upload_file(self, bucket_name, file_path, object_name=None):
		pass

	@abstractmethod
	def upload_directory(self, bucket_name, dir_path, use_relative_path=True, s3_prefix=""):
		pass

	@abstractmethod
	def list_objects(self, bucket_name, prefix="", suffix=None):
		pass

	@abstractmethod
	def download_files(self, bucket_name, s3_path, output_folder, objects_keys=None):
		pass

	@abstractmethod
	def delete_file(self, bucket_name, s3_path):
		pass

	@abstractmethod
	def move_object(self, src_bucket_name, src_key, dst_bucket_name, dst_key):
		pass

class Boto3S3Connector(object):
	def __init__(self, config):
		session = boto3.Session(
			aws_access_key_id=config.get("access_key") or None,
			aws_secret_access_key=config.get("secret_key") or None,
		)

		resource_kwargs = dict(
			config=Config(
				connect_timeout=10,
				read_timeout=300,
				retries={"max_attempts": 5, "mode": "standard"},
				signature_version="s3v4",
				s3={"addressing_style": "path"},
				max_pool_connections=50,
			)
		)
		if config.get("endpoint_url"):
			resource_kwargs["endpoint_url"] = config["endpoint_url"]
			resource_kwargs["region_name"] = "default"

		self.s3_resource = session.resource('s3', **resource_kwargs)
		self.buckets = []

	def item_exists_in_s3(self, bucket, prefix):
		"""Return True if at least one object exists under prefix in the bucket."""
		try:
			client = self.s3_resource.meta.client
			response = client.list_objects_v2(
				Bucket=bucket, Prefix=f"{prefix}/", MaxKeys=1
			)
			return response.get("KeyCount", 0) > 0
		except Exception as e:
			logging.warning(f"[Sentinel] S3 existence check failed for {prefix}: {e} — will re-process")
			return False
	
	def list_objects(self, bucket_name, prefix: str = "", suffix: str | None = None):
		try:
			client = self.s3_resource.meta.client
			paginator = client.get_paginator("list_objects_v2")

			kwargs = {"Bucket": bucket_name}
			if prefix:
				kwargs["Prefix"] = prefix

			results = []
			for page in paginator.paginate(**kwargs):
				for obj in page.get("Contents", []) or []:
					key = obj["Key"]
					if suffix is None or key.endswith(suffix):
						results.append(key)

			return results
		except Exception as e:
			logging.error(f"❌ Error listing objects: {e}")
			return []

	def download_prefix(self, bucket_name, prefix, destination, use_relative_path=True):
		# Collections are *lazy* paginated; no manual ContinuationToken handling needed
		filtered_objects = self.list_objects(bucket_name, "{}/".format(prefix))

		for object_key in filtered_objects:
			if use_relative_path:
				current_object_output_folder = Path(os.path.join(destination, object_key)).parent
				os.makedirs(current_object_output_folder, exist_ok=True)
			else:
				current_object_output_folder = destination
			self.download_files(bucket_name, object_key, current_object_output_folder)

	def read_file(self, bucket_name, s3_path, target_suffix=""):
		product = s3_path.lstrip("/eodata/")
		bucket = self.s3_resource.Bucket(bucket_name)

		matching_files = [obj for obj in bucket.objects.filter(Prefix=product) if product in obj.key and obj.key.endswith(tuple([target_suffix]))]

		files_content = []
		for matched_file in matching_files:
			# Get the object from S3
			obj = self.s3_resource.Object(bucket_name, matched_file.key)
			file_content = obj.get()["Body"].read()  # Read and decode
			files_content.append(file_content)

		return files_content

	def create_bucket(self, bucket_name):
		try:
			bucket = self.s3_resource.Bucket(bucket_name)

			if bucket.creation_date:
				logging.warning(f"❌ Bucket '{bucket_name}' already exists!")    
				return
			
			self.s3_resource.create_bucket(Bucket=bucket_name)
			self.buckets.append(bucket_name)
			logging.info(f"✅ Bucket '{bucket_name}' created successfully!")
		except Exception as e:
			logging.error(f"❌ Error creating bucket: {e}")

	def upload_file(self, bucket_name, file_path, object_name=None, verbose=True):
		if object_name is None:
			object_name = os.path.basename(file_path)

		retry_count = 0
		while retry_count < 5:
			try:
				self.s3_resource.Bucket(bucket_name).upload_file(file_path, object_name)
				if verbose:
					logging.info(f"✅ File uploaded successfully: {bucket_name}/{object_name}")
				return True
			except ClientError as e:
				error_code = e.response['Error']['Code']
				if error_code in ('429', '503', 'SlowDown'):
					retry_count += 1
					wait_time = 2 ** retry_count
					logging.warning(f"Upload throttled. Retrying {object_name} in {wait_time}s...")
					time.sleep(wait_time)
				else:
					logging.error(f"❌ Error uploading file: {e}")
					raise
			except Exception as e:
				logging.error(f"❌ Error uploading file: {e}")
				raise

		logging.error(f"❌ Upload failed after retries: {bucket_name}/{object_name}")
		return False

	def upload_directory(self, bucket_name, dir_path, use_relative_path=True, s3_prefix=""):
		"""
		Uploads an entire directory to the S3 bucket.

		:param dir_path: Local directory to upload
		:param s3_prefix: Optional prefix in S3 (e.g., "backup/")
		"""
		if not os.path.isdir(dir_path):
			logging.error("❌ Provided path is not a directory.")
			return

		for root, _, files in os.walk(dir_path):
			for file in files:
				file_path = os.path.join(root, file)
				# Generate S3 object key
				if use_relative_path:
					relative_path = os.path.relpath(file_path, dir_path)
					object_name = os.path.join(s3_prefix, relative_path).replace("\\", "/")
				else:
					object_name = os.path.join(s3_prefix, file)

				self.upload_file(bucket_name, file_path, object_name)

	def delete_file(self, bucket_name, object_key):
		bucket = self.s3_resource.Bucket(bucket_name)
		obj = bucket.Object(object_key)
		obj.delete()
		logging.info("✅ {} deleted".format(object_key))

	def download_files(self, bucket_name, s3_path, output_folder, objects_keys=None):
		product = s3_path.lstrip("s3://eodata/")
		bucket = self.s3_resource.Bucket(bucket_name)
		# Using the client directly is often faster for transfer operations
		s3_client = self.s3_resource.meta.client 

		if objects_keys is None:
			matching_files = list(bucket.objects.filter(Prefix=product))
		else:
			matching_files = objects_keys
		
		if not matching_files:
			raise FileNotFoundError(f"Could not find any files for {product}")

		# Optimized Transfer Config
		download_config = TransferConfig(
			multipart_threshold=15 * 1024 * 1024,  # Lower to 15MB to trigger parallel download sooner
			max_concurrency=15,                   # Slightly higher concurrency
			multipart_chunksize=15 * 1024 * 1024, # Match chunk size to threshold
			use_threads=True
		)

		success_count = 0
		for file in matching_files:
			if file.key.endswith("/"): continue

			output_filename = os.path.join(output_folder, os.path.basename(file.key))
			
			retry_count = 0
			downloaded = False
			
			while retry_count < 5 and not downloaded:
				try:
					# Use the client for direct transfer
					s3_client.download_file(
						Bucket=bucket_name,
						Key=file.key,
						Filename=output_filename,
						Config=download_config
					)
					downloaded = True
					success_count += 1
					# Removed time.sleep(0.3) - don't penalize success!
				except ClientError as e:
					error_code = e.response['Error']['Code']
					if error_code == '429' or error_code == '503': # Handle throttling/slowdown
						retry_count += 1
						wait_time = 2 ** retry_count
						logging.warning(f"Throttled. Retrying {file.key} in {wait_time}s...")
						time.sleep(wait_time)
					else:
						logging.error(f"Permanent error downloading {file.key}: {e}")
						raise 

		return success_count == len([f for f in matching_files if not f.key.endswith("/")])

	def download_files_old(self, bucket_name, s3_path, output_folder, objects_keys=None):
		product = s3_path.lstrip("s3://eodata/")
		bucket = self.s3_resource.Bucket(bucket_name)

		if objects_keys is None:
			matching_files = [obj for obj in bucket.objects.filter(Prefix=product)]
		else:
			matching_files = objects_keys
		
		if not matching_files:
			raise FileNotFoundError(f"Could not find any files for {product}")

		download_config = TransferConfig(
			multipart_threshold=50 * 1024 * 1024,  # 25 MB
			max_concurrency=10,  # Use 10 threads
			multipart_chunksize=50 * 1024 * 1024,  # 25 MB per chunk
			use_threads=True  # Enable multi-threading
		)

		keys_downloaded = []
		for idx, file in enumerate(matching_files):
			if file.key.endswith("/"):
				# Skip directories
				continue
			try:
				output_filename = os.path.join(output_folder, file.key.split("/")[-1])
				# Proceed to download the file, overwriting if it exists
				retry_count = 0
				keys_downloaded.append({
					"key": file.key,
					"path": output_filename,
					"downloaded": False
				})
		
				while retry_count < 5:
					try:
						bucket.download_file(file.key, output_filename, Config=download_config)
						keys_downloaded[-1]["downloaded"] = True
						time.sleep(0.3)
						break  # Break out of retry loop on success
					except ClientError as e:
						if e.response['Error']['Code'] == '429':
							retry_count += 1
							wait_time = 2 ** retry_count
							logging.warning(f"429 Too Many Requests for {file.key}. Retrying in {wait_time} seconds...")
							time.sleep(wait_time)
						else:
							error_message = f"Failed to download {file.key}, error: {e}"
							logging.error(error_message)
							raise Exception(error_message)
			except Exception as e:
				error_message = f"Failed to download {file.key}, error: {e}"
				logging.error(error_message)
				raise Exception(error_message)

		for i in range(len(keys_downloaded)):
			if keys_downloaded[i]["downloaded"] == True:
				continue

			time.sleep(10)
			retry_count = 0
			while retry_count < 5:
				try:
					bucket.download_file(keys_downloaded[i]["key"], keys_downloaded[i]["path"], Config=download_config)
					keys_downloaded[-1]["downloaded"] = True
					break  # Break out of retry loop on success
				except ClientError as e:
					if e.response['Error']['Code'] == '429':
						retry_count += 1
						wait_time = 2 ** retry_count
						logging.warning("429 Too Many Requests for {}. Retrying in {} seconds...".format(keys_downloaded[i]["key"], wait_time), style="bold yellow")
						time.sleep(wait_time)
					else:
						error_message = "Failed to download {}, error: {}".format(keys_downloaded[i]["key"], e)
						logging.error(error_message)
						raise Exception(error_message)

		number_of_files_downloaded = 0
		for i in range(len(keys_downloaded)):
			if keys_downloaded[i]["downloaded"]:
				number_of_files_downloaded += 1
		
		return number_of_files_downloaded == len(keys_downloaded)
	
	def move_object(self, src_bucket_name, src_key, dst_bucket_name, dst_key):
		src_bucket = self.s3_resource.Bucket(src_bucket_name)
		copy_source = {
			'Bucket': src_bucket_name,
			'Key': src_key,
		}
		
		dst_bucket = self.s3_resource.Bucket(dst_bucket_name) if src_bucket_name != dst_bucket_name else src_bucket
		dst_obj = dst_bucket.Object(dst_key)
		dst_obj.copy(copy_source)

		src_obj = src_bucket.Object(src_key)
		src_obj.delete()