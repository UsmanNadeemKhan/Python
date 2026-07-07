# MT5/mt5_connection.py
import MetaTrader5 as mt5

class MT5Connection:
    def __init__(self):
        if not mt5.initialize():
            raise ConnectionError(f"MT5 initialize failed, error code: {mt5.last_error()}")
        print("MT5 initialized successfully")

    def shutdown(self):
        mt5.shutdown()
        print("MT5 shutdown")

    def get_account_info(self):
        info = mt5.account_info()
        if info is None:
            print("Failed to get account info")
            return None
        return {
            "Account Number": info.login,
            "Leverage": info.leverage,
            "Balance": info.balance,
            "Equity": info.equity,
            "Margin": info.margin,
            "Free Margin": info.margin_free,
            "Margin Level": info.margin_level
        }

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    mt5_conn = MT5Connection()
    
    account = mt5_conn.get_account_info()
    if account:
        for key, value in account.items():
            print(f"{key}: {value}")
    
    mt5_conn.shutdown()
