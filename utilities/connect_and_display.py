"""
Supabase Database Connection Example
This script connects to a Supabase database and displays sample data
"""

import os
from dotenv import load_dotenv
from supabase import create_client, Client

# Load environment variables from .env file
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
# Prefer service role for server-side scripts; fall back to anon
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
TABLE_NAME = os.getenv("SUPABASE_TABLE", "users")

if not SUPABASE_URL or not SUPABASE_KEY:
    print("Error: SUPABASE_URL and Supabase keys must be set in .env")
    print("Set SUPABASE_URL, and either SUPABASE_SERVICE_ROLE_KEY (server) or SUPABASE_ANON_KEY (client)")
    exit(1)

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

print("✓ Successfully connected to Supabase!")
print(f"URL: {SUPABASE_URL}")
print(f"Table: {TABLE_NAME}\n")

# Example 1: List all tables in the database
# Uncomment to use:
# try:
#     tables = supabase.table('information_schema.tables').select('*').execute()
#     print("Tables in database:")
#     for table in tables.data:
#         print(f"  - {table['table_name']}")
# except Exception as e:
#     print(f"Error fetching tables: {e}")

# Example 2: Query a specific table
# Replace 'users' with your table name
try:
    # Fetch all records from 'users' table (limit to 10 for demo)
    response = supabase.table(TABLE_NAME).select("*").limit(10).execute()
    
    print(f"Sample data from '{TABLE_NAME}' table:")
    print(f"Records found: {len(response.data)}\n")
    
    if response.data:
        for i, record in enumerate(response.data, 1):
            print(f"Record {i}:")
            for key, value in record.items():
                print(f"  {key}: {value}")
            print()
    else:
        print("No records found in the 'users' table")
        
except Exception as e:
    print(f"Error fetching data: {e}")
    print("\nNote: Replace 'users' with your actual table name")

# Example 3: Insert data (uncomment to use)
# try:
#     new_record = {
#         "name": "John Doe",
#         "email": "john@example.com"
#     }
#     response = supabase.table('users').insert(new_record).execute()
#     print(f"✓ Record inserted successfully: {response.data}")
# except Exception as e:
#     print(f"Error inserting data: {e}")

# Example 4: Update data (uncomment to use)
# try:
#     updated_record = supabase.table('users').update(
#         {"name": "Jane Doe"}
#     ).eq("id", 1).execute()
#     print(f"✓ Record updated: {updated_record.data}")
# except Exception as e:
#     print(f"Error updating data: {e}")

# Example 5: Delete data (uncomment to use)
# try:
#     response = supabase.table('users').delete().eq("id", 1).execute()
#     print(f"✓ Record deleted")
# except Exception as e:
#     print(f"Error deleting data: {e}")
