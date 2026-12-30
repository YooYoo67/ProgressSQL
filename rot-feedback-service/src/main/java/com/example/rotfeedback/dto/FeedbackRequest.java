package com.example.rotfeedback.dto;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import com.fasterxml.jackson.databind.annotation.JsonNaming;

/**
 * Matches Python {@code build_feedback_async} POST body ({@code pred_sql}, {@code gold_sql}, …).
 */
@JsonIgnoreProperties(ignoreUnknown = true)
@JsonInclude(JsonInclude.Include.NON_NULL)
@JsonNaming(PropertyNamingStrategies.SnakeCaseStrategy.class)
public class FeedbackRequest {

    private String predSql;
    private String goldSql;
    /** Optional pre-serialized gold structure (JSON string). */
    private String goldRot;
    private String dbId;
    private String schemaId;

    public String getPredSql() {
        return predSql;
    }

    public void setPredSql(String predSql) {
        this.predSql = predSql;
    }

    public String getGoldSql() {
        return goldSql;
    }

    public void setGoldSql(String goldSql) {
        this.goldSql = goldSql;
    }

    public String getGoldRot() {
        return goldRot;
    }

    public void setGoldRot(String goldRot) {
        this.goldRot = goldRot;
    }

    public String getDbId() {
        return dbId;
    }

    public void setDbId(String dbId) {
        this.dbId = dbId;
    }

    public String getSchemaId() {
        return schemaId;
    }

    public void setSchemaId(String schemaId) {
        this.schemaId = schemaId;
    }
}
