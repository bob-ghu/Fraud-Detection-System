package main

import (
    "encoding/json"
    "fmt"
    "time"

    "github.com/hyperledger/fabric-contract-api-go/contractapi"
)

// Simple fraud asset - only 6 attributes
type FraudAsset struct {
    ID          string  `json:"id"`
    CardHash    string  `json:"cardHash"`
    Amount      float64 `json:"amount"`
    Merchant    string  `json:"merchant"`
    Timestamp   string  `json:"timestamp"`
    RiskScore   float64 `json:"riskScore"`
    CreatedBy   string  `json:"createdBy"`
}

type FraudChaincode struct {
    contractapi.Contract
}

// CreateAsset - Simple function to create a fraud asset
func (fc *FraudChaincode) CreateAsset(ctx contractapi.TransactionContextInterface, 
    id string, cardHash string, amount float64, merchant string) error {
    
    // Get which organization is creating this
    clientOrg, err := ctx.GetClientIdentity().GetMSPID()
    if err != nil {
        clientOrg = "Unknown"
    }

    // Simple risk calculation (you can make this smarter later)
    riskScore := 0.1
    if amount > 1000 {
        riskScore = 0.7
    }

    asset := FraudAsset{
        ID:          id,
        CardHash:    cardHash,
        Amount:      amount,
        Merchant:    merchant,
        Timestamp:   time.Now().Format("2006-01-02 15:04:05"),
        RiskScore:   riskScore,
        CreatedBy:   clientOrg,
    }

    assetJSON, err := json.Marshal(asset)
    if err != nil {
        return err
    }

    return ctx.GetStub().PutState(id, assetJSON)
}

// GetAsset - Read an asset by ID
func (fc *FraudChaincode) GetAsset(ctx contractapi.TransactionContextInterface, id string) (*FraudAsset, error) {
    assetJSON, err := ctx.GetStub().GetState(id)
    if err != nil {
        return nil, fmt.Errorf("failed to read asset: %v", err)
    }
    if assetJSON == nil {
        return nil, fmt.Errorf("asset %s does not exist", id)
    }

    var asset FraudAsset
    err = json.Unmarshal(assetJSON, &asset)
    if err != nil {
        return nil, err
    }

    return &asset, nil
}

// GetAllAssets - Get all assets (for demo)
func (fc *FraudChaincode) GetAllAssets(ctx contractapi.TransactionContextInterface) ([]*FraudAsset, error) {
    resultsIterator, err := ctx.GetStub().GetStateByRange("", "")
    if err != nil {
        return nil, err
    }
    defer resultsIterator.Close()

    var assets []*FraudAsset
    for resultsIterator.HasNext() {
        queryResponse, err := resultsIterator.Next()
        if err != nil {
            return nil, err
        }

        var asset FraudAsset
        err = json.Unmarshal(queryResponse.Value, &asset)
        if err != nil {
            return nil, err
        }
        assets = append(assets, &asset)
    }

    return assets, nil
}

func main() {
    chaincode, err := contractapi.NewChaincode(&FraudChaincode{})
    if err != nil {
        panic(err)
    }

    if err := chaincode.Start(); err != nil {
        panic(err)
    }
}