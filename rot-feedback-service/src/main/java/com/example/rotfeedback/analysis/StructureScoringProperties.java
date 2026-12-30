package com.example.rotfeedback.analysis;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

@Component
@ConfigurationProperties(prefix = "rot.scoring")
public class StructureScoringProperties {
    private double alphaLocal = 0.70;

    private double weightJoin = 0.22;
    private double weightWhere = 0.20;
    private double weightSelect = 0.16;
    private double weightGroup = 0.10;
    private double weightOrder = 0.06;
    private double weightTable = 0.12;
    private double weightDistinct = 0.04;
    private double weightCounts = 0.10;

    private double thresholdJoin = 0.60;
    private double thresholdWhere = 0.60;
    private double thresholdSelect = 0.60;
    private double thresholdGroup = 0.65;
    private double thresholdOrder = 0.65;
    private double thresholdTable = 0.70;

    private double tierHigh = 0.85;
    private double tierMedium = 0.65;

    public double getAlphaLocal() {
        return alphaLocal;
    }

    public void setAlphaLocal(double alphaLocal) {
        this.alphaLocal = alphaLocal;
    }

    public double getWeightJoin() {
        return weightJoin;
    }

    public void setWeightJoin(double weightJoin) {
        this.weightJoin = weightJoin;
    }

    public double getWeightWhere() {
        return weightWhere;
    }

    public void setWeightWhere(double weightWhere) {
        this.weightWhere = weightWhere;
    }

    public double getWeightSelect() {
        return weightSelect;
    }

    public void setWeightSelect(double weightSelect) {
        this.weightSelect = weightSelect;
    }

    public double getWeightGroup() {
        return weightGroup;
    }

    public void setWeightGroup(double weightGroup) {
        this.weightGroup = weightGroup;
    }

    public double getWeightOrder() {
        return weightOrder;
    }

    public void setWeightOrder(double weightOrder) {
        this.weightOrder = weightOrder;
    }

    public double getWeightTable() {
        return weightTable;
    }

    public void setWeightTable(double weightTable) {
        this.weightTable = weightTable;
    }

    public double getWeightDistinct() {
        return weightDistinct;
    }

    public void setWeightDistinct(double weightDistinct) {
        this.weightDistinct = weightDistinct;
    }

    public double getWeightCounts() {
        return weightCounts;
    }

    public void setWeightCounts(double weightCounts) {
        this.weightCounts = weightCounts;
    }

    public double getThresholdJoin() {
        return thresholdJoin;
    }

    public void setThresholdJoin(double thresholdJoin) {
        this.thresholdJoin = thresholdJoin;
    }

    public double getThresholdWhere() {
        return thresholdWhere;
    }

    public void setThresholdWhere(double thresholdWhere) {
        this.thresholdWhere = thresholdWhere;
    }

    public double getThresholdSelect() {
        return thresholdSelect;
    }

    public void setThresholdSelect(double thresholdSelect) {
        this.thresholdSelect = thresholdSelect;
    }

    public double getThresholdGroup() {
        return thresholdGroup;
    }

    public void setThresholdGroup(double thresholdGroup) {
        this.thresholdGroup = thresholdGroup;
    }

    public double getThresholdOrder() {
        return thresholdOrder;
    }

    public void setThresholdOrder(double thresholdOrder) {
        this.thresholdOrder = thresholdOrder;
    }

    public double getThresholdTable() {
        return thresholdTable;
    }

    public void setThresholdTable(double thresholdTable) {
        this.thresholdTable = thresholdTable;
    }

    public double getTierHigh() {
        return tierHigh;
    }

    public void setTierHigh(double tierHigh) {
        this.tierHigh = tierHigh;
    }

    public double getTierMedium() {
        return tierMedium;
    }

    public void setTierMedium(double tierMedium) {
        this.tierMedium = tierMedium;
    }
}
